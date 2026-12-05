"""
The SLM loaded through Hugging Face transformers.

Two things need the weights themselves rather than an HTTP endpoint:

  * DPO: training needs gradients and per-token log-probabilities, and a
    trained LoRA adapter has to be attached to the model to be evaluated;
  * a benchmark in which reasoning can be switched OFF. See below.

So the DPO stages always run through this module, and the benchmark does
when `GRAG_SLM_BACKEND=hf` (`slm.call_slm`), on the checkpoint
`config.HF_MODEL`.

THE OLLAMA TAG IS A DIFFERENT CHECKPOINT
----------------------------------------
`qwen3:4b` in Ollama is not a quantisation of `Qwen/Qwen3-4B`. Its chat
template ends every prompt with an opened `<think>` block, whatever `think`
is set to: it is the thinking-only release. Asked not to think it reasons
anyway, in the visible reply. `Qwen/Qwen3-4B` is the earlier hybrid release
whose template honours `enable_thinking`. Numbers from the two are not
comparable, and "chain of thought against no reasoning" can only be measured
on this one. The DPO evaluation always includes its own un-adapted base row
for the same reason.
"""

from __future__ import annotations

from . import config


class HFGenerator:
    """One loaded model, with an optional LoRA adapter swapped in and out."""

    def __init__(self, model_id: str | None = None, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id or config.HF_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=dtype).to(self.device)
        self.model.eval()
        self.adapter: str | None = None

    # --- adapters ----------------------------------------------------------

    def set_adapter(self, path) -> None:
        """Attach a trained LoRA adapter, replacing any already attached."""
        from peft import PeftModel

        self.clear_adapter()
        self.model = PeftModel.from_pretrained(self.model, str(path))
        self.model.eval()
        self.adapter = str(path)

    def clear_adapter(self) -> None:
        """Back to the un-adapted base model."""
        if self.adapter is not None:
            # unload(), not merge_and_unload(): the base weights must come
            # back bit-identical for the next adapter or the base row.
            self.model = self.model.unload()
            self.model.eval()
            self.adapter = None

    # --- prompting ---------------------------------------------------------

    def render(self, system_prompt: str, user_prompt: str,
               thinking: bool = False) -> str:
        """
        The exact string the model sees, ending where its answer starts.

        Rendered once and stored with every preference pair, so training
        scores the answer against precisely the prompt it was sampled from.
        `thinking=True` lets the model open with a `<think>` block.
        """
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=thinking)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    # --- generation --------------------------------------------------------

    def _generate(self, prompts: list[str], n: int, temperature: float,
                  top_p: float, max_new_tokens: int, seed: int) -> list[list[dict]]:
        import torch

        tokenizer = self.tokenizer
        tokenizer.padding_side = "left"      # decoder-only: pad before the prompt
        inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
        sampling = temperature > 0
        kwargs = {"max_new_tokens": max_new_tokens, "do_sample": sampling,
                  "num_return_sequences": n,
                  "pad_token_id": tokenizer.pad_token_id}
        if sampling:
            kwargs.update(temperature=temperature, top_p=top_p)
        else:
            # Silence "generation flags are not valid" for the checkpoint's
            # default sampling settings when decoding greedily.
            kwargs.update(temperature=None, top_p=None, top_k=None)

        torch.manual_seed(seed)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **kwargs)

        prompt_length = inputs["input_ids"].shape[1]
        stop_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
        results: list[list[dict]] = []
        for i in range(len(prompts)):
            group = []
            for row in output[i * n:(i + 1) * n]:
                new_tokens = row[prompt_length:].tolist()
                group.append({
                    "text": tokenizer.decode(new_tokens,
                                             skip_special_tokens=True).strip(),
                    # No stop token means the answer ran into the token cap
                    # and is cut off mid-sentence.
                    "truncated": not any(t in stop_ids for t in new_tokens),
                })
            results.append(group)
        return results

    def sample(self, prompt: str, n: int, temperature: float, top_p: float = 0.95,
               max_new_tokens: int = 384, seed: int = 42) -> list[dict]:
        """`n` sampled answers to one prompt."""
        import torch

        try:
            return self._generate([prompt], n, temperature, top_p,
                                  max_new_tokens, seed)[0]
        except torch.OutOfMemoryError:
            if n == 1:
                raise
        # A long prompt held n times does not fit: draw the samples in two
        # halves. Retried outside the handler, where the failed call's
        # tensors are no longer referenced by the traceback.
        BatchedChat._release()
        half = n // 2
        return (self.sample(prompt, half, temperature, top_p, max_new_tokens, seed)
                + self.sample(prompt, n - half, temperature, top_p,
                              max_new_tokens, seed + half))

    def greedy(self, prompts: list[str], max_new_tokens: int = 384,
               batch_size: int = 4, seed: int = 42) -> list[dict]:
        """One deterministic answer per prompt, returned in the given order."""
        import torch

        # Batch prompts of similar length together so short ones are not
        # padded out to the longest in the whole set.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        answers: list[dict | None] = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            try:
                groups = self._generate([prompts[i] for i in batch], 1, 0.0, 1.0,
                                        max_new_tokens, seed)
            except torch.OutOfMemoryError:
                groups = None
            if groups is None:
                # Long prompts: one at a time (outside the handler, so the
                # failed call's memory has been returned).
                BatchedChat._release()
                groups = [self._generate([prompts[i]], 1, 0.0, 1.0,
                                         max_new_tokens, seed)[0] for i in batch]
            for i, group in zip(batch, groups):
                answers[i] = group[0]
        return answers


class BatchedChat:
    """
    Many callers, one GPU: requests made from several threads are collected
    and generated together.

    The benchmark asks for answers from a pool of threads
    (`benchmark.run(workers=...)`). Each call here blocks until its answer is
    ready; behind it one worker thread takes whatever requests are waiting,
    groups those that can share a `generate` call (same thinking setting,
    same sampling settings, same length cap) and runs them as a batch. On a
    16 GB card that is several times the throughput of one request at a
    time.

    Greedy answers do not depend on what else was in the batch beyond
    floating-point noise from padding. Sampled answers (self-consistency) do:
    a batch is seeded once, from its first request, so they are reproducible
    in distribution but not token for token.
    """

    def __init__(self, generator: HFGenerator | None = None,
                 max_batch: int = 8, max_tokens: int = 22_000,
                 wait_seconds: float = 0.05):
        import queue
        import threading

        self.generator = generator or HFGenerator()
        self.max_batch = max_batch
        # Prompt plus reply tokens summed over a batch; what bounds memory.
        self.max_tokens = max_tokens
        self.wait_seconds = wait_seconds
        self._queue: "queue.Queue[dict]" = queue.Queue()
        self._held: list[dict] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def chat(self, system_prompt: str, user_prompt: str, thinking: bool = False,
             temperature: float = 0.0, top_p: float = 0.95, seed: int = 42,
             max_new_tokens: int = 256) -> tuple[str, dict]:
        """(reply text, {'done_reason': 'stop' | 'length', ...}). Blocks."""
        results, tokens = self._submit(system_prompt, user_prompt, thinking,
                                       temperature, top_p, seed, max_new_tokens, 1)
        return results[0]["text"], {
            "done_reason": "length" if results[0]["truncated"] else "stop",
            "prompt_eval_count": tokens, "backend": "hf",
            "model": self.generator.model_id}

    def samples(self, system_prompt: str, user_prompt: str, n: int,
                temperature: float = 0.7, top_p: float = 0.95, seed: int = 42,
                max_new_tokens: int = 512) -> list[dict]:
        """
        `n` sampled replies to ONE prompt, as [{'text', 'truncated'}].

        The prompt is read once and the replies are drawn side by side, which
        for self-consistency is five answers for little more than the cost
        of one. Blocks.
        """
        return self._submit(system_prompt, user_prompt, False, temperature,
                            top_p, seed, max_new_tokens, n)[0]

    def _submit(self, system_prompt, user_prompt, thinking, temperature, top_p,
                seed, max_new_tokens, n) -> tuple[list[dict], int]:
        import threading

        prompt = self.generator.render(system_prompt, user_prompt, thinking)
        request = {
            # Counted by the worker thread: the tokenizer is not safe to use
            # from two threads at once (one call pads, the other does not,
            # and the padded batch comes back ragged).
            "prompt": prompt, "tokens": None,
            # Requests for several samples never share a batch: `n` is part
            # of the key and such a batch is capped at one prompt below.
            "key": (bool(thinking), float(temperature), float(top_p),
                    int(max_new_tokens), int(n)),
            "seed": int(seed), "done": threading.Event(), "result": None,
            "error": None,
        }
        self._queue.put(request)
        request["done"].wait()
        if request["error"] is not None:
            raise request["error"]
        return request["result"], request["tokens"]

    def _serve(self) -> None:
        import queue
        import time

        while True:
            if not self._held:
                self._held.append(self._queue.get())
            time.sleep(self.wait_seconds)        # let the other threads queue up
            while True:
                try:
                    self._held.append(self._queue.get_nowait())
                except queue.Empty:
                    break

            # Serve whichever kind of request has the most waiting: a full
            # batch is several times cheaper per answer than a batch of one.
            waiting: dict[tuple, int] = {}
            for request in self._held:
                waiting[request["key"]] = waiting.get(request["key"], 0) + 1
            key = max(waiting, key=waiting.get)
            for request in self._held:
                if request["tokens"] is None:
                    request["tokens"] = self.generator.count_tokens(request["prompt"])
            batch, rest, tokens = [], [], 0
            # Shortest prompts together, so padding is small.
            for request in sorted(self._held, key=lambda r: r["tokens"]):
                cost = (request["tokens"] + key[3]) * key[4]
                limit = 1 if key[4] > 1 else self.max_batch
                fits = (request["key"] == key and len(batch) < limit
                        and (not batch or tokens + cost <= self.max_tokens))
                if fits:
                    batch.append(request)
                    tokens += cost
                else:
                    rest.append(request)
            self._held = rest

            self._run(batch, key)

    def _run(self, batch: list[dict], key: tuple) -> None:
        """Generate one batch; if it does not fit in memory, halve it."""
        import torch

        _, temperature, top_p, max_new_tokens, n = key
        out_of_memory = failure = None
        try:
            groups = self.generator._generate(
                [r["prompt"] for r in batch], n, temperature, top_p,
                max_new_tokens, batch[0]["seed"])
            for request, group in zip(batch, groups):
                request["result"] = group
        except torch.OutOfMemoryError as exc:
            out_of_memory = str(exc).split(". ")[0]
        except Exception as exc:  # noqa: BLE001 - reported to each caller
            failure = f"{type(exc).__name__}: {exc}"

        # Handled OUTSIDE the except blocks, and with the message rather than
        # the exception. While an exception is being handled its traceback
        # keeps the failed call's tensors alive; retrying from inside the
        # handler, or handing the exception to the callers, means the memory
        # is never returned and every later batch fails as well.
        if out_of_memory is not None:
            self._release()
            if len(batch) > 1:
                middle = len(batch) // 2
                self._run(batch[:middle], key)
                self._run(batch[middle:], key)
                return
            if n > 1:
                # Several samples of one long prompt: draw them one at a
                # time instead. Slower, but the prompt is held once, not n
                # times.
                try:
                    batch[0]["result"] = [
                        self.generator._generate(
                            [batch[0]["prompt"]], 1, temperature, top_p,
                            max_new_tokens, batch[0]["seed"] + i)[0][0]
                        for i in range(n)]
                    out_of_memory = None
                except torch.OutOfMemoryError as exc:
                    out_of_memory = str(exc).split(". ")[0]
                if out_of_memory is not None:
                    self._release()
            if out_of_memory is not None:
                batch[0]["error"] = RuntimeError(
                    f"out of GPU memory: {out_of_memory}")
        elif failure is not None:
            self._release()
            for request in batch:
                request["error"] = RuntimeError(failure)
        for request in batch:
            request["done"].set()

    @staticmethod
    def _release() -> None:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


_chat: BatchedChat | None = None
_chat_lock = __import__("threading").Lock()


def shared_chat() -> BatchedChat:
    """The process-wide batched model, loaded on first use (and only once)."""
    global _chat
    with _chat_lock:
        if _chat is None:
            _chat = BatchedChat(max_batch=config.HF_BATCH)
    return _chat
