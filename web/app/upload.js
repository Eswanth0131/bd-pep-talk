"use client";

import { useEffect, useRef, useState } from "react";

/** Upload a structure, queue a search, then poll the job for progress. */
export default function Upload({ onStart, onParsed, onResult, onBusy }) {
  const input = useRef(null);
  const request = useRef(null);
  useEffect(() => () => request.current?.abort(), []);

  function newRequest() {
    request.current?.abort();
    request.current = new AbortController();
    return request.current.signal;
  }
  const [parsed, setParsed] = useState(null);
  const [chains, setChains] = useState([]);
  const [rejected, setRejected] = useState(null);
  const [status, setStatus] = useState(null);
  const [error, setError] = useState("");
  const [maxPatches, setMaxPatches] = useState(150);
  const [k, setK] = useState(8);
  const [strategy, setStrategy] = useState("buriedness");

  const reset = () => { setParsed(null); setRejected(null); setStatus(null); setError(""); };

  async function choose(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    const signal = newRequest();
    reset();
    onStart();
    setStatus({ stage: "reading " + file.name, progress: 0 });
    const body = new FormData();
    body.append("file", file);
    try {
      const response = await fetch("/api/upload", { method: "POST", body, signal });
      const data = await response.json();
      if (signal.aborted) return;
      if (!response.ok) {
        // Show the parser's reason code from FastAPI's error response.
        setRejected(data?.detail ?? { code: "HTTP_" + response.status, reason: "upload refused" });
        setStatus(null);
        return;
      }
      setParsed(data);
      onParsed(data);
      setChains(data.default_chains ?? []);
      setMaxPatches(data.defaults?.max_patches ?? 150);
      setStatus(null);
    } catch (err) {
      if (signal.aborted) return;
      setError(err.message || "The upload failed.");
      setStatus(null);
    }
  }

  function toggle(id) {
    setChains((current) =>
      current.includes(id) ? current.filter((c) => c !== id) : [...current, id]);
  }

  async function search() {
    if (!parsed) return;
    const signal = newRequest();
    setError("");
    onBusy(true);
    setStatus({ stage: "queued", progress: 0 });
    try {
      const response = await fetch("/api/upload/" + parsed.upload_id + "/search", {
        method: "POST",
        signal,
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ chains, k: Number(k), max_patches: Number(maxPatches), strategy }),
      });
      const job = await response.json();
      if (signal.aborted) return;
      if (!response.ok) throw new Error(job?.detail ?? "The search could not be queued.");
      await poll(job.job_id, signal);
    } catch (err) {
      if (!signal.aborted) { setError(err.message); setStatus(null); }
    } finally {
      if (!signal.aborted) onBusy(false);
    }
  }

  async function poll(jobId, signal) {
    while (!signal.aborted) {
      const response = await fetch("/api/jobs/" + jobId, { signal });
      const job = await response.json();
      if (signal.aborted) return;
      if (!response.ok) throw new Error(job?.detail ?? "Lost track of the job.");
      setStatus({ stage: job.stage, progress: job.progress, elapsed: job.elapsed_seconds });
      if (job.status === "done") {
        setStatus({ stage: "done", progress: 1, elapsed: job.elapsed_seconds });
        // Pass the job ID so the viewer can request the pose and structure.
        onResult(job.result, jobId);
        return;
      }
      if (job.status === "error") {
        setRejected(job.error);
        setStatus(null);
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  }

  const encoder = parsed?.query_encoder;

  return <section className="panel upload">
    <h2>Upload a protein</h2>
    <p>
      A PDB or mmCIF structure. Waters, ions, ligands and nucleic acid are dropped;
      the protein chains you select become one target surface, and every surface
      patch on it is searched against the library.
    </p>

    <input ref={input} type="file" aria-label="Protein structure file"
           accept=".pdb,.ent,.cif,.mmcif,.gz,.txt" onChange={choose} />

    {rejected && <p role="alert" className="rejected">
      <strong>{rejected.code}</strong> — {rejected.reason}
      {rejected.detail ? <> ({rejected.detail})</> : null}
    </p>}
    {error && <p role="alert">{error}</p>}

    {parsed && <>
      <dl>
        <div><dt>Structure</dt><dd>{parsed.source_id}</dd></div>
        <div><dt>Residues</dt><dd>{parsed.n_residues}</dd></div>
        {parsed.resolution ? <div><dt>Resolution</dt><dd>{parsed.resolution} Å</dd></div> : null}
        {parsed.dropped_hetero_atoms
          ? <div><dt>Non-protein atoms dropped</dt><dd>{parsed.dropped_hetero_atoms}</dd></div>
          : null}
      </dl>

      {parsed.warnings?.length ? <ul className="warnings">
        {parsed.warnings.map((line) => <li key={line}>{line}</li>)}
      </ul> : null}

      <fieldset>
        <legend>Target chains</legend>
        {parsed.chains.map((chain) => (
          <label key={chain.chain_id}>
            <input type="checkbox" checked={chains.includes(chain.chain_id)}
                   onChange={() => toggle(chain.chain_id)} />
            <strong>{chain.chain_id}</strong> · {chain.n_residues} aa
            {chain.looks_like_peptide ? <em> looks like a bound peptide</em> : null}
            <code className="seq">{chain.sequence.slice(0, 40)}{chain.sequence.length > 40 ? "…" : ""}</code>
          </label>
        ))}
      </fieldset>

      <fieldset className="row">
        <legend>Search</legend>
        <label>Query patches
          <input type="number" min="1" max="2048" value={maxPatches}
                 onChange={(e) => setMaxPatches(e.target.value)} />
        </label>
        <label>Fragments per patch
          <input type="number" min="1" max="50" value={k}
                 onChange={(e) => setK(e.target.value)} />
        </label>
        <label>Centres
          <select value={strategy} onChange={(e) => setStrategy(e.target.value)}>
            <option value="buriedness">most buried first (pockets)</option>
            <option value="uniform">even coverage</option>
          </select>
        </label>
      </fieldset>

      {encoder && !encoder.available && <p role="alert" className="rejected">
        <strong>No usable query encoder</strong> — {encoder.reason}
      </p>}

      <button className="primary" onClick={search}
              disabled={!chains.length || !!status && status.progress < 1 && status.stage !== "done"
                        || (encoder && !encoder.available)}>
        Find motifs
      </button>
      {!chains.length && <p>Select at least one chain.</p>}
    </>}

    {status && <p role="status" className="progress">
      <span style={{ width: Math.round(100 * (status.progress ?? 0)) + "%" }} />
      {status.stage}{status.elapsed ? ` · ${status.elapsed}s` : ""}
    </p>}
  </section>;
}
