import time
import torch
import torch.nn.functional as F
import math


def compute_jsd(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    """JSD in nats. upcast and clamp first -- a ~150k vocab softmax underflows and the log goes to -inf"""
    p = F.softmax(logits_p.float(), dim=-1).clamp_min(1e-12)
    q = F.softmax(logits_q.float(), dim=-1).clamp_min(1e-12)
    m = 0.5 * (p + q)
    jsd = 0.5 * (torch.sum(p * (p.log() - m.log())) + torch.sum(q * (q.log() - m.log())))
    return float(jsd.item())


def build_prompts(tokenizer, model_name: str, context: str, question: str, enable_thinking: bool = False):
    ctx_user = (
        f"Answer the question based on the given context. Be concise.\n\n"
        f"Context: {context}\n\nQuestion: {question}"
    )
    noctx_user = f"Answer the question concisely.\n\nQuestion: {question}"

    if "Base" in model_name:
        return f"{ctx_user}\nAnswer:", f"{noctx_user}\nAnswer:"

    kwargs = {"tokenize": False, "add_generation_prompt": True}
    if "Qwen3" in model_name:
        kwargs["enable_thinking"] = enable_thinking

    ctx_prompt = tokenizer.apply_chat_template([{"role": "user", "content": ctx_user}], **kwargs)
    noctx_prompt = tokenizer.apply_chat_template([{"role": "user", "content": noctx_user}], **kwargs)
    return ctx_prompt, noctx_prompt


@torch.no_grad()
def generate_phase_aware_cad(
    model,
    tokenizer,
    model_name: str,
    context: str,
    question: str,
    mode: str = "cad_all",
    alpha: float = 1.0,
    max_new_tokens: int = 64,
    enable_thinking: bool = False,
) -> dict:
    device = model.device
    ctx_prompt, noctx_prompt = build_prompts(tokenizer, model_name, context, question, enable_thinking)

    ctx_ids = tokenizer(ctx_prompt, return_tensors="pt").input_ids.to(device)
    noctx_ids = tokenizer(noctx_prompt, return_tensors="pt").input_ids.to(device)
    base_noctx_ids = noctx_ids.clone()

    think_end_id = tokenizer.convert_tokens_to_ids("</think>")
    eos_id = tokenizer.eos_token_id

    t0 = time.perf_counter()
    # both branches run in every mode, greedy included, so the latencies
    # in the tables are comparable. a real one-branch greedy would be ~half
    out_ctx = model(input_ids=ctx_ids, use_cache=True)
    logits_ctx = out_ctx.logits[:, -1, :]
    past_ctx = out_ctx.past_key_values

    out_noctx = model(input_ids=noctx_ids, use_cache=True)
    logits_noctx = out_noctx.logits[:, -1, :]
    past_noctx = out_noctx.past_key_values

    in_thinking = enable_thinking
    generated_ids: list[int] = []
    jsd_think: list[float] = []
    jsd_answer: list[float] = []

    for _ in range(max_new_tokens):
        # logged on every token (see the thinking run). adacad also reads this as alpha_t
        jsd = compute_jsd(logits_ctx, logits_noctx)
        if in_thinking:
            jsd_think.append(jsd)
        else:
            jsd_answer.append(jsd)

        if mode == "greedy":
            active_alpha = 0.0
        elif mode == "cad_all":
            active_alpha = alpha
        elif mode == "adacad":
            # adacad uses jsd in bits for alpha_t, kept between 0 and 1
            active_alpha = min(1.0, max(0.0, jsd / math.log(2.0)))
        elif mode == "cad_think":
            active_alpha = alpha if in_thinking else 0.0
        elif mode in ("cad_answer", "cad_answer_clean"):
            active_alpha = 0.0 if in_thinking else alpha
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Shi et al. CAD: boost the context logits, subtract the no-context ones
        adjusted_logits = (1.0 + active_alpha) * logits_ctx - active_alpha * logits_noctx
        next_token = torch.argmax(adjusted_logits, dim=-1, keepdim=True)
        tok_id = int(next_token.item())
        generated_ids.append(tok_id)

        if tok_id == eos_id:
            break

        if in_thinking and tok_id == think_end_id:
            in_thinking = False
            if mode == "cad_answer_clean":
                # rebuild the no-context cache from the question only. the trace usually
                # restates the passage, and if that stays on both branches the contrast
                # on the answer tokens drops to ~0 (that's the collapse we measured)
                out_noctx = model(input_ids=base_noctx_ids, use_cache=True)
                logits_noctx = out_noctx.logits[:, -1, :]
                past_noctx = out_noctx.past_key_values
                out_ctx = model(input_ids=next_token, past_key_values=past_ctx, use_cache=True)
                logits_ctx = out_ctx.logits[:, -1, :]
                past_ctx = out_ctx.past_key_values
                continue

        out_ctx = model(input_ids=next_token, past_key_values=past_ctx, use_cache=True)
        logits_ctx = out_ctx.logits[:, -1, :]
        past_ctx = out_ctx.past_key_values

        out_noctx = model(input_ids=next_token, past_key_values=past_noctx, use_cache=True)
        logits_noctx = out_noctx.logits[:, -1, :]
        past_noctx = out_noctx.past_key_values

    latency = time.perf_counter() - t0
    full_text = tokenizer.decode(generated_ids, skip_special_tokens=False)

    if "</think>" in full_text:
        think_text, answer_text = full_text.split("</think>", 1)
        think_text = think_text.replace("<think>", "").strip()
        answer_text = tokenizer.decode(
            tokenizer.encode(answer_text, add_special_tokens=False), skip_special_tokens=True
        ).strip()
    else:
        think_text = ""
        answer_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "think_text": think_text,
        "answer_text": answer_text,
        "jsd_think_mean": sum(jsd_think) / max(1, len(jsd_think)),
        "jsd_answer_mean": sum(jsd_answer) / max(1, len(jsd_answer)),
        "n_think_tokens": len(jsd_think),
        "n_answer_tokens": len(jsd_answer),
        "latency_sec": latency,
    }