"""Client LLM locale: Ollama, endpoint OpenAI-compatibile (llama.cpp/vLLM) o stub.

Il default e' Ollama con `qwen3:4b`. Il reasoning di Qwen3 viene disattivato
(`think: false`) per contenere latenza e token; se il server non supporta il
parametro, viene semplicemente ignorato. Per le versioni di Ollama che non
conoscono `think`, il token `/no_think` viene aggiunto al prompt (funziona con
il template di Qwen3).

Ogni chiamata aggiorna `last_meta`, che riporta `truncated` (il modello ha
esaurito `num_predict`), `done_reason` e i token usati: serve a distinguere una
risposta completa da una tagliata a meta' frase.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

import requests

from .config import Config
from .utils import strip_thinking

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.provider = str(cfg.get_path("llm.provider", "ollama")).lower()
        self.base_url = str(cfg.get_path("llm.base_url", "http://localhost:11434")).rstrip("/")
        self.model = str(cfg.get_path("llm.model", "qwen3:4b"))
        self.api_key = cfg.get_path("llm.api_key", None)
        self.temperature = float(cfg.get_path("llm.temperature", 0.1))
        # `llm.num_predict` e' il nome nativo di Ollama; `llm.max_tokens` resta
        # come alias storico. Se sono impostati entrambi vince num_predict.
        self.max_tokens = int(cfg.get_path("llm.max_tokens", 512))
        num_predict = cfg.get_path("llm.num_predict", None)
        self.num_predict = int(num_predict) if num_predict not in (None, "") else None
        self.timeout = int(cfg.get_path("llm.timeout", 300))
        self.num_ctx = int(cfg.get_path("llm.num_ctx", 8192))
        # `think` puo' essere true/false oppure "auto". Con "auto" si chiede a
        # /api/show quali valori il modello supporta: se il modello dichiara
        # `values: [true]` il reasoning NON e' disattivabile, e insistere con
        # `think: false` e' controproducente (Ollama lo accetta e infila il
        # ragionamento dentro `content`, vedi ollama#12917 e ollama#13154).
        raw_think = cfg.get_path("llm.think", "auto")
        if isinstance(raw_think, str):
            v = raw_think.strip().lower()
            if v in ("true", "yes", "1", "on"):
                self.think: Any = True
            elif v in ("false", "no", "0", "off"):
                self.think = False
            else:
                self.think = "auto"
        elif raw_think is None:
            self.think = "auto"
        else:
            self.think = bool(raw_think)
        self._thinking_controls: Optional[Dict[str, Any]] = None
        self._think_warned = False
        self.retries = int(cfg.get_path("llm.retries", 2))
        self.language = str(cfg.get_path("llm.language", "it"))
        # /no_think nel prompt: rete di sicurezza per Ollama che ignora `think`
        self.disable_thinking_in_prompt = bool(
            cfg.get_path("llm.disable_thinking_in_prompt", True)
        )
        self.last_meta: Dict[str, Any] = {}

    # ------------------------------------------------------------------ API
    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        self.last_meta = {
            "provider": self.provider,
            "truncated": False,
            "done_reason": "stop",
            "num_predict": self._resolve_num_predict(max_tokens),
        }
        if self.provider == "stub":
            return self._stub(messages, json_mode=json_mode)

        last_err: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                if self.provider == "ollama":
                    return self._ollama(messages, temperature, max_tokens, json_mode)
                if self.provider == "openai":
                    return self._openai(messages, temperature, max_tokens, json_mode)
                raise LLMError(f"Provider LLM sconosciuto: {self.provider}")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt < self.retries:
                    wait = 2 ** attempt
                    log.warning("LLM errore (%s), retry %d/%d tra %ss", exc, attempt + 1, self.retries, wait)
                    time.sleep(wait)
        raise LLMError(f"LLM non raggiungibile: {last_err}") from last_err

    def complete(self, prompt: str, **kwargs: Any) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kwargs)

    # ------------------------------------------------------------ provider
    def thinking_controls(self, refresh: bool = False) -> Dict[str, Any]:
        """Valori di `think` dichiarati dal modello in /api/show.

        Ritorna ``{"values": [...], "default": ...}``. `values` contiene i
        valori accettati: ``[true, false]`` = il reasoning si puo' spegnere,
        ``[true]`` = si puo' solo accendere (non disattivabile), ``[false]`` =
        modello senza reasoning, ``None`` = nessun metadato.
        """
        if self._thinking_controls is not None and not refresh:
            return self._thinking_controls
        info: Dict[str, Any] = {"values": None, "default": None, "error": None}
        if self.provider == "ollama":
            try:
                r = requests.post(
                    f"{self.base_url}/api/show", json={"model": self.model}, timeout=10
                )
                if r.status_code < 400:
                    th = (r.json() or {}).get("thinking")
                    if isinstance(th, dict):
                        info["values"] = th.get("values")
                        info["default"] = th.get("default")
            except Exception as exc:  # noqa: BLE001
                info["error"] = str(exc)
        self._thinking_controls = info
        return info

    def _resolve_think(self) -> Optional[bool]:
        """Valore di `think` da inviare, oppure None per non inviarlo affatto.

        Con `llm.think: auto` la scelta segue i metadati del modello. Il caso
        importante: se il modello accetta solo `true`, si invia `true` — cosi'
        Ollama separa il ragionamento in `message.thinking` invece di
        riversarlo in `content`. Non e' "spreco": e' l'unico modo di avere una
        risposta pulita su un modello non disattivabile.
        """
        if self.provider != "ollama":
            return None
        if isinstance(self.think, bool):
            return self.think
        values = self.thinking_controls().get("values")
        if not values:
            return None
        if False in values:
            return False
        if True in values:
            return True
        return None

    def _ollama(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> str:
        think_value = self._resolve_think()
        payload: Dict[str, Any] = {
            "model": self.model,
            # con think: true il reasoning va in `message.thinking`: non serve
            # (e sarebbe contraddittorio) aggiungere /no_think al prompt
            "messages": self._apply_no_think(messages, enabled=think_value is not True),
            "stream": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_predict": self._resolve_num_predict(max_tokens),
                "num_ctx": self.num_ctx,
            },
        }
        if think_value is not None:
            payload["think"] = think_value
        if json_mode:
            payload["format"] = "json"
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        if r.status_code == 400 and "think" in payload:
            # versioni di Ollama che non conoscono il parametro `think`
            payload.pop("think", None)
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        if r.status_code >= 400:
            raise LLMError(f"Ollama HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        message = data.get("message") or {}
        content = message.get("content", "") or ""
        thinking = message.get("thinking", "") or ""
        done_reason = data.get("done_reason") or ("length" if data.get("done") is False else "stop")
        self.last_meta = {
            "provider": "ollama",
            "model": self.model,
            "done_reason": done_reason,
            "truncated": done_reason == "length",
            "eval_count": data.get("eval_count"),
            "prompt_eval_count": data.get("prompt_eval_count"),
            "thinking_chars": len(thinking),
            "think": think_value,
            "num_predict": payload["options"]["num_predict"],
        }
        if think_value is False and thinking and not self._think_warned:
            # Ollama ha accettato `think: false` ma ha comunque prodotto
            # ragionamento: e' il percorso rotto noto (ollama#12917).
            self._think_warned = True
            log.warning(
                "Il server ha ignorato `think: false` e ha comunque ragionato "
                "(%d caratteri). Sui modelli qwen3 non-instruct il reasoning "
                "non e' disattivabile: usa la variante `-instruct` oppure "
                "`llm.think: auto`.",
                len(thinking),
            )
        if not content:
            # il budget e' finito dentro il reasoning: nessuna risposta utile
            raise LLMError(
                "Risposta Ollama vuota"
                + (" (budget esaurito nel reasoning)" if thinking else "")
                + f": {json.dumps(data)[:300]}"
            )
        return strip_thinking(content)

    def _openai(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float],
        max_tokens: Optional[int],
        json_mode: bool,
    ) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._apply_no_think(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": self._resolve_num_predict(max_tokens),
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(
            f"{self.base_url}/v1/chat/completions", json=payload, headers=headers, timeout=self.timeout
        )
        if r.status_code >= 400:
            raise LLMError(f"OpenAI-compat HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        finish = choice.get("finish_reason") or "stop"
        self.last_meta = {
            "provider": "openai",
            "model": self.model,
            "done_reason": finish,
            "truncated": finish == "length",
            "eval_count": (data.get("usage") or {}).get("completion_tokens"),
            "prompt_eval_count": (data.get("usage") or {}).get("prompt_tokens"),
            "thinking_chars": 0,
            "num_predict": payload["max_tokens"],
        }
        return strip_thinking(content)

    # ---------------------------------------------------------------- stub
    def _stub(self, messages: List[Dict[str, str]], json_mode: bool = False) -> str:
        """Provider deterministico per test offline (nessun modello)."""
        prompt = messages[-1]["content"] if messages else ""
        if json_mode:
            return json.dumps({"ok": True})
        if "CONTEXT_SENTENCE" in prompt:
            title = "documento"
            if "Documento: «" in prompt:
                title = prompt.split("Documento: «", 1)[1].split("»", 1)[0]
            snippet = ""
            if "Chunk da contestualizzare:" in prompt:
                snippet = prompt.split("Chunk da contestualizzare:", 1)[1]
                snippet = snippet.split("Scrivi 1-2 frasi", 1)[0].strip().replace("\n", " ")
            return f"Estratto da «{title}» che tratta: {snippet[:120]}."
        if "ANSWER" in prompt:
            return (
                "Risposta di test (provider stub): il contesto recuperato e' stato usato "
                "per generare questa risposta. [1]"
            )
        if "TOPIC_LABEL" in prompt or "Etichetta (2-4 parole" in prompt:
            return "Argomento di test"
        return "ok"

    # ------------------------------------------------------------- helpers
    def _resolve_num_predict(self, max_tokens: Optional[int]) -> int:
        """Budget di token per la generazione, con precedenza esplicita.

        ordine: argomento della chiamata > llm.num_predict > llm.max_tokens
        """
        if max_tokens is not None:
            return int(max_tokens)
        if self.num_predict is not None:
            return int(self.num_predict)
        return int(self.max_tokens)

    def _apply_no_think(
        self, messages: List[Dict[str, str]], enabled: bool = True
    ) -> List[Dict[str, str]]:
        """Aggiunge /no_think all'ultimo messaggio utente per i modelli Qwen3.

        E' una rete di sicurezza per i server che non conoscono `think`: senza
        di essa il modello scriverebbe il reasoning dentro `content`.

        Va disattivata quando si invia `think: true` per ottenere la
        separazione in `message.thinking`: le due istruzioni si contraddicono.
        """
        if not enabled or not self.disable_thinking_in_prompt:
            return messages
        if "qwen3" not in self.model.lower():
            return messages
        if not messages:
            return messages
        out = [dict(m) for m in messages]
        last = out[-1]
        if last.get("role") == "user" and "/no_think" not in last.get("content", ""):
            last["content"] = last.get("content", "") + "\n/no_think"
        return out

    @property
    def last_truncated(self) -> bool:
        return bool(self.last_meta.get("truncated"))

    def chat_with_continuation(
        self,
        messages: List[Dict[str, str]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_continuations: int = 2,
        continuation_prompt: str = "Continua esattamente da dove ti sei interrotto, senza ripetere nulla.",
        abort_if: Optional[Callable[[str], bool]] = None,
    ) -> str:
        """Chiama il modello e, se la risposta e' troncata, la prosegue.

        Ollama restituisce `done_reason: "length"` quando esaurisce
        `num_predict`. In quel caso si rimanda la conversazione con la risposta
        parziale come turno dell'assistente e si chiede di continuare.
        Ritorna il testo completo e aggiorna `last_meta["continuations"]`.
        """
        text = self.chat(messages, temperature=temperature, max_tokens=max_tokens)
        continuations = 0
        while self.last_truncated and continuations < max_continuations:
            # Se il testo prodotto finora e' gia' ragionamento/bozza, proseguirlo
            # non produce una risposta: il modello continuerebbe a ragionare e
            # brucerebbe altri `num_predict`. Meglio fermarsi e lasciare che il
            # chiamante recuperi o finalizzi la bozza.
            if abort_if is not None and abort_if(text):
                log.warning(
                    "Continuazione interrotta: il testo e' gia' ragionamento/bozza, "
                    "proseguirlo non produrrebbe una risposta."
                )
                break
            continuations += 1
            log.warning(
                "Risposta troncata (done_reason=%s, %s token): continuazione %d/%d",
                self.last_meta.get("done_reason"),
                self.last_meta.get("eval_count"),
                continuations,
                max_continuations,
            )
            followup = list(messages) + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": continuation_prompt},
            ]
            chunk = self.chat(followup, temperature=temperature, max_tokens=max_tokens)
            if not chunk.strip():
                break
            sep = "" if text.endswith(("\n", " ")) else " "
            text = text + sep + chunk
        self.last_meta["continuations"] = continuations
        return text

    def thinking_probe(self) -> Dict[str, Any]:
        """Diagnostica il reasoning: disattivabile? separato? dentro `content`?

        Tre esiti distinti, perche' il rimedio e' diverso:

        - ``disattivabile``: il modello accetta ``think: false`` e la risposta
          e' pulita. E' il caso migliore.
        - ``non_disattivabile``: ``/api/show`` dichiara ``values: [true]``. Il
          reasoning non si puo' spegnere: con ``think: false`` Ollama lo
          riversa in ``content`` (bug noto ollama#12917, ollama#13154). Rimedio:
          variante ``-instruct`` del modello, oppure ``think: true`` e lettura
          del campo separato ``message.thinking``.
        - ``ignorato``: il server accetta il parametro ma non lo applica.

        Costa poche decine di token, quindi si puo' eseguire in `rag doctor`.
        """
        result: Dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "supported": None,
            "honored": None,
            "values": None,
            "default": None,
            "verdict": None,
            "note": "",
        }
        if self.provider == "stub":
            result.update(
                {"supported": False, "honored": True, "verdict": "stub", "note": "provider stub"}
            )
            return result
        if self.provider != "ollama":
            result["note"] = "controllo disponibile solo per Ollama"
            return result

        # 1) cosa dichiara il modello
        controls = self.thinking_controls(refresh=True)
        values = controls.get("values")
        result["values"] = values
        result["default"] = controls.get("default")
        result["supported"] = bool(values) if values is not None else None
        if controls.get("error"):
            result["note"] = f"/api/show non raggiungibile: {controls['error']}"

        from .utils import looks_like_reasoning

        def _ask(think_value: Optional[bool]) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "model": self.model,
                "messages": [{"role": "user", "content": "Rispondi solo: 4"}],
                "stream": False,
                "options": {"num_predict": 256, "temperature": 0.0},
            }
            if think_value is not None:
                payload["think"] = think_value
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
            msg = (r.json() or {}).get("message") or {}
            return {
                "content": (msg.get("content") or "").strip(),
                "thinking": (msg.get("thinking") or "").strip(),
            }

        # 2) `think: false` produce una risposta pulita?
        try:
            off = _ask(False)
        except Exception as exc:  # noqa: BLE001
            result["note"] = (result["note"] + " ").strip() + f"/api/chat non raggiungibile: {exc}"
            return result

        if off["thinking"]:
            # separato correttamente: il parametro funziona
            result["honored"] = True
            result["verdict"] = "disattivabile"
            result["note"] = (result["note"] + " think: false onorato.").strip()
            return result
        if not off["content"]:
            result["honored"] = False
            result["verdict"] = "ignorato"
            result["note"] = (result["note"] + " risposta vuota con think: false.").strip()
            return result

        result["sample"] = off["content"][:160]
        result["honored"] = not looks_like_reasoning(off["content"])
        if result["honored"]:
            result["verdict"] = "disattivabile"
            return result

        # 3) `think: false` ha sporcato `content`: il reasoning e' separabile
        #    con `think: true`? Se si', il modello non e' disattivabile ma
        #    possiamo comunque ottenere una risposta pulita.
        try:
            on = _ask(True)
            if on["thinking"] and on["content"] and not looks_like_reasoning(on["content"]):
                result["verdict"] = "non_disattivabile"
                result["note"] = (
                    "il modello dichiara values=%s: il reasoning non e' "
                    "disattivabile, ma con think: true viene separato in "
                    "message.thinking." % (values,)
                )
                return result
        except Exception:  # noqa: BLE001
            pass

        result["verdict"] = "ignorato"
        result["note"] = (result["note"] + " think: false ignorato.").strip()
        return result

    def health(self) -> Dict[str, Any]:
        if self.provider == "stub":
            return {"ok": True, "provider": "stub", "model": "stub"}
        try:
            if self.provider == "ollama":
                r = requests.get(f"{self.base_url}/api/tags", timeout=5)
                r.raise_for_status()
                models = [m.get("name") for m in r.json().get("models", [])]
                return {
                    "ok": any(self.model.split(":")[0] in (m or "") for m in models),
                    "provider": "ollama",
                    "model": self.model,
                    "available_models": models,
                }
            r = requests.get(f"{self.base_url}/v1/models", timeout=5)
            return {"ok": r.status_code < 400, "provider": "openai", "model": self.model}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "provider": self.provider, "model": self.model, "error": str(exc)}
