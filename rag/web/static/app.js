// Logica della pagina: un solo componente Alpine.js, nessuno storico.
// Ogni domanda sostituisce la risposta precedente; niente viene salvato nel
// browser (no localStorage, no cookie).

function ragApp() {
  return {
    question: "",
    k: 8,
    useTopics: true,
    useRerank: true,
    includeDerived: true,

    loading: false,
    error: "",
    result: null,
    elapsed: 0,
    _timer: null,
    _controller: null,

    status: "loading", // loading | ready | error
    statusDetail: "",
    footer: "",

    get statusText() {
      return { loading: "modelli in caricamento", ready: "pronto", error: "non disponibile" }[this.status];
    },
    get statusClass() {
      return this.status;
    },
    get elapsedLabel() {
      return this.elapsed > 0 ? ` (${this.elapsed} s)` : "…";
    },

    async init() {
      await this.pollStatus();
    },

    async pollStatus() {
      try {
        const r = await fetch("api/status", { cache: "no-store" });
        const s = await r.json();
        this.footer = `v${s.version} · ${s.model}`;
        if (s.defaults) {
          if (s.defaults.k) this.k = s.defaults.k;
          this.useTopics = !!s.defaults.use_topics;
          this.useRerank = !!s.defaults.use_rerank;
          this.includeDerived = !!s.defaults.include_derived;
        }
        if (s.ready) {
          this.status = "ready";
          this.statusDetail = "";
          return;
        }
        if (s.error) {
          this.status = "error";
          this.statusDetail = s.error;
          this.error = "Inizializzazione fallita: " + s.error;
          return;
        }
        this.status = "loading";
        setTimeout(() => this.pollStatus(), 2000);
      } catch (e) {
        this.status = "error";
        this.statusDetail = String(e);
        setTimeout(() => this.pollStatus(), 4000);
      }
    },

    clear() {
      this.question = "";
      this.result = null;
      this.error = "";
      this.$refs.question.focus();
    },

    async ask() {
      const q = this.question.trim();
      if (!q || this.loading) return;

      this.loading = true;
      this.error = "";
      this.result = null;
      this.elapsed = 0;
      this._timer = setInterval(() => this.elapsed++, 1000);
      this._controller = new AbortController();

      try {
        const r = await fetch("api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            k: this.k || null,
            use_topics: this.useTopics,
            use_rerank: this.useRerank,
            include_derived: this.includeDerived,
          }),
          signal: this._controller.signal,
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok) {
          throw new Error(data.error || `HTTP ${r.status}`);
        }
        this.result = data;
      } catch (e) {
        this.error = e.name === "AbortError" ? "Richiesta annullata." : String(e.message || e);
      } finally {
        clearInterval(this._timer);
        this.loading = false;
      }
    },
  };
}
