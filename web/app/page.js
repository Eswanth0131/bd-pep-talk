"use client";

import { useEffect, useRef, useState } from "react";

import Upload from "./upload";

async function get(path, signal) {
  const response = await fetch("/api/" + path, { signal });
  if (!response.ok) {
    const detail = await response.json().catch(() => null);
    throw new Error(detail?.detail ?? "The API is unavailable. Check that FastAPI is running.");
  }
  return response.json();
}

/** Draw the uploaded protein, target patch and selected binder pose. */
function Scene({ geometry, structure }) {
  const canvas = useRef(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    let active = true;
    let viewer;
    const element = canvas.current;
    import("3dmol/build/3Dmol.js").then((module) => {
      if (!active) return;
      const mol = module.default ?? module;
      viewer = mol.createViewer(element, { backgroundColor: "#171c23" });

      const contacts = geometry?.contact_residues || [];
      const byChain = {};
      for (const residue of contacts) {
        (byChain[residue.chain_id] ||= []).push(residue.resseq);
      }
      if (structure?.text) {
        viewer.addModel(structure.text, structure.format || "pdb");
        viewer.setStyle({}, { cartoon: { color: "#55606e", opacity: 0.8 } });
        // Highlight contact residues with sticks.
        for (const [chain, resi] of Object.entries(byChain)) {
          viewer.setStyle({ chain, resi }, {
            cartoon: { color: "#8d99a8" },
            stick: { radius: 0.16, colorscheme: "yellowCarbon" },
          });
        }
      }
      for (const [points, color] of [
        [geometry?.target_points ?? [], "#e8aa55"],
        [geometry?.posed_points ?? [], "#81e3c4"],
      ]) {
        for (const [x, y, z] of points) {
          viewer.addSphere({ center: { x, y, z }, radius: 0.32, color, opacity: 0.9 });
        }
      }
      // zoomTo needs an atom selection, so use the contact residues.
      const chains = Object.keys(byChain);
      if (structure?.text && chains.length) {
        viewer.zoomTo(chains.length === 1
          ? { chain: chains[0], resi: byChain[chains[0]] }
          : { or: chains.map((chain) => ({ chain, resi: byChain[chain] })) });
        viewer.zoom(0.8);
      } else {
        viewer.zoomTo();
      }
      viewer.render();
    }).catch(() => { if (active) setError(true); });

    return () => {
      active = false;
      if (viewer) viewer.clear();
      element.replaceChildren();
    };
  }, [geometry, structure]);

  return <>
    <div className="scene" ref={canvas} aria-label={geometry ? "Target surface patch and posed candidate fragment surface" : "Uploaded protein structure"} />
    {error && <p role="alert">The 3D scene could not start. Check that WebGL is available.</p>}
    <div className="legend">
      {geometry && <><span>● Target surface patch</span><span>● Posed seed</span></>}
      {structure?.text && <span className="muted">● Uploaded structure</span>}
      {geometry?.contact_residues?.length
        ? <span className="contacts">● {geometry.contact_residues.length} contact residues (sticks)</span>
        : null}
    </div>
  </>;
}

/** Rank relative to retrieved candidates; no absolute score threshold is calibrated. */
function percentile(values, value, lowerIsBetter) {
  if (values.length < 2) return null;
  const better = values.filter((v) => (lowerIsBetter ? v < value : v > value)).length;
  return Math.round(100 * (1 - better / values.length));
}

function Signal({ term, value, verdict, meaning, trust }) {
  return <div className={"signal" + (trust ? " trust-" + trust : "")}>
    <dt>{term}</dt>
    <dd>{value}{verdict ? <em> {verdict}</em> : null}</dd>
    <p>{meaning}</p>
  </div>;
}

/** Show geometry separately from encoder scores; an untrained encoder is only a baseline. */
function FitPanel({ result, pose, hit, allRanked, site }) {
  if (!hit) return null;
  const clashes = allRanked.map((h) => h.clash_pairs);
  const contacts = allRanked.map((h) => h.contact_fraction);
  const distances = allRanked.map((h) => h._distance);
  const clashRank = percentile(clashes, hit.clash_pairs, true);
  const contactRank = percentile(contacts, hit.contact_fraction, false);
  const distanceRank = percentile(distances, hit._distance, true);

  const vote = result.consistency_votes?.find((v) => v.group === hit.source_id);
  const votes = vote?.votes ?? 0;
  const patches = result.query_patch_count ?? result.queries.length;

  return <section className="panel fit">
    <div className="heading">
      <h2>How well does this fit?</h2>
      <span><code className="seq">{hit.frag_sequence}</code> from {hit.source_id}:{hit.chain_id}</span>
    </div>

    <p className="muted">
      Nothing here is evidence that this fragment binds. It is evidence that the
      fragment is worth testing, and the signals below are not equally
      trustworthy — the geometric ones are measured, the retrieval score is only
      as good as the encoder that produced it. Comparisons are against the{" "}
      {allRanked.length} candidates this search returned, not against an absolute
      scale: nobody has calibrated what a good clash count is for this pipeline.
    </p>

    <dl className="signals">
      <Signal term="Clashing point pairs" trust="high"
              value={`${hit.clash_pairs} of ${pose ? pose.point_pairs.toLocaleString() : "…"}`}
              verdict={clashRank === null ? null : `· fewer clashes than ${clashRank}% of the candidates for this protein`}
              meaning="Surface points driven closer than 0.8 Å once the fragment is posed. Pure geometry: a high count means this placement is physically impossible, whatever the score says." />
      <Signal term="Closest approach" trust="high"
              value={pose ? `${pose.min_distance} Å` : "…"}
              meaning="Nearest pair of surface points. Below about 1 Å the two surfaces are interpenetrating; 2–4 Å is contact." />
      <Signal term="Surface in contact" trust="high"
              value={`${(100 * hit.contact_fraction).toFixed(2)}%`}
              verdict={contactRank === null ? null : `· more contact than ${contactRank}% of the candidates for this protein`}
              meaning="Point pairs within 4 Å. A fragment that merely avoids clashing by sitting off the surface scores low here, which is the point of showing both." />
      <Signal term="Consistency votes" trust={result.votes_informative ? "high" : "none"}
              value={result.votes_informative ? `${votes} of ${patches} patches` : "not informative"}
              meaning={result.votes_informative
                ? `How many of the ${patches} query patches independently retrieved a fragment from ${hit.source_id}. Several patches agreeing is harder to get by chance than one good match.`
                : `This target contributes ${patches} query patch, so every candidate ties at one vote. Voting needs several patches per target.`} />
      <Signal term="Specificity margin" trust={result.votes_informative ? "high" : "none"}
              value={result.votes_informative ? result.specificity_margin : "n/a"}
              meaning="Gap between the top two structures' vote counts. A margin of 0 means the search did not prefer one parent structure over the next." />
      <Signal term="Retrieval distance" trust={result.trained ? "medium" : "low"}
              value={hit._distance.toFixed(4)}
              verdict={distanceRank === null ? null : `· closer than ${distanceRank}% of the candidates for this protein`}
              meaning={result.trained
                ? "Squared L2 between unit-norm embeddings from the trained checkpoint. Smaller is more similar in the learned space."
                : "Squared L2 between embeddings from the UNTRAINED geometric descriptor. It measures whether two surfaces look alike, not whether they fit together, so treat the ordering as a baseline rather than a prediction."} />
      <Signal term="Residues it touches" trust="high"
              value={pose?.contact_residues
                ? `${pose.contact_residues.length} residues`
                : (pose ? "not computed" : "…")}
              meaning={pose?.contact_residues?.length
                ? "On your structure, within 4.5 Å of the posed seed: "
                  + pose.contact_residues.slice(0, 12)
                      .map((r) => `${r.resname}${r.resseq}${r.icode}`).join(", ")
                  + (pose.contact_residues.length > 12 ? ", …" : "")
                  + ". Drawn as sticks in the viewer. Check they are residues you believe line a site."
                : "Only computed for an uploaded structure, where the parsed file is still on the server."} />
      <Signal term="Structural verification" trust="none"
              value={result.verification?.status ?? "not run"}
              meaning={result.verification?.reason ?? "Boltz-2 re-folding of the complex is not wired into this build, so no independent check of the pose exists."} />
    </dl>
  </section>;
}

function Stat({ term, value, title }) {
  return <div title={title}><dt>{term}</dt><dd>{value}</dd></div>;
}

/** Group hits by target patch. */
function PerPatch({ result, onPick, picked }) {
  const [open, setOpen] = useState(0);
  const items = result.queries;
  return <section className="panel">
    <h2>Structural motifs per target surface patch</h2>
    <p>
      {items.length} surface patch{items.length === 1 ? "" : "es"} on{" "}
      {result.query_extraction
        ? <>chain {result.query_extraction.chains_searched.join("+")} of the upload,
            chosen {result.query_extraction.center_strategy === "buriedness"
              ? "most-buried-first" : "for even coverage"} at{" "}
            {result.query_extraction.center_spacing} Å spacing
            {result.query_extraction.patches_dropped_incomplete
              ? `, ${result.query_extraction.patches_dropped_incomplete} dropped for an incomplete neighbourhood`
              : ""}</>
        : "the target"}
      . Each patch is searched on its own, so a fragment that several patches retrieve
      is the more credible hit. <strong>Pick any row</strong> to see that seed posed
      against the structure.
    </p>
    <ol className="patches">
      {items.map((item, index) => (
        <li key={item.patch_id}>
          <button aria-expanded={open === index} onClick={() => setOpen(open === index ? -1 : index)}>
            <strong>{item.site ? `${item.site.chain_id} ${item.site.center_residue}` : item.patch_id}</strong>
            {item.site ? <small> · centre {item.site.center_xyz.join(", ")} Å · buriedness {item.site.buriedness}</small> : null}
            <small> · best {item.hits[0]?.frag_sequence ?? "—"}</small>
          </button>
          {open === index && <table>
            <thead><tr>
              <th scope="col">#</th><th scope="col">Fragment</th><th scope="col">Source</th>
              <th scope="col">Distance</th><th scope="col">Clashes</th><th scope="col">Score</th>
            </tr></thead>
            <tbody>
              {item.hits.map((hit, rank) => {
                const chosen = picked?.patchId === item.patch_id && picked?.hitId === hit.id;
                return <tr key={hit.id} className={chosen ? "picked" : undefined}
                           aria-selected={chosen || undefined}
                           onClick={() => onPick(item.patch_id, hit.id)}>
                  <td>{rank + 1}</td>
                  <td><code className="seq">{hit.frag_sequence}</code></td>
                  <td>{hit.source_id}:{hit.chain_id}</td>
                  <td>{hit._distance.toFixed(4)}</td>
                  <td>{hit.clash_pairs}</td>
                  <td>{hit.score.toFixed(4)}</td>
                </tr>;
              })}
            </tbody>
          </table>}
        </li>
      ))}
    </ol>
  </section>;
}

export default function Page() {
  const [meta, setMeta] = useState(null);
  const [targets, setTargets] = useState([]);
  const [selected, setSelected] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [query, setQuery] = useState("");
  const [uploaded, setUploaded] = useState(false);
  const [uploadId, setUploadId] = useState(null);
  const [uploadKey, setUploadKey] = useState(0);
  const uploadMode = useRef(false);
  const viewEpoch = useRef(0);
  const activeUploadId = useRef(null);
  const [busy, setBusy] = useState(false);
  const [jobId, setJobId] = useState(null);
  const [picked, setPicked] = useState(null);     // {patchId, hitId}
  const [pose, setPose] = useState(null);
  const [structure, setStructure] = useState(null);
  const [structureError, setStructureError] = useState("");
  const [poseError, setPoseError] = useState("");

  useEffect(() => {
    const controller = new AbortController();
    get("targets", controller.signal).then((data) => {
      setMeta(data);
      setTargets(data.targets);
      if (!uploadMode.current) setSelected(data.targets[0]?.id ?? "");
    }).catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!selected || uploaded) return;
    const epoch = viewEpoch.current;
    const controller = new AbortController();
    get("targets/" + encodeURIComponent(selected) + "/demo?k=8", controller.signal)
      .then((data) => {
        if (!controller.signal.aborted && !uploadMode.current && epoch === viewEpoch.current) setResult(data);
      })
      .catch((err) => { if (!controller.signal.aborted && !uploadMode.current && epoch === viewEpoch.current) setError(err.message); });
    return () => controller.abort();
  }, [selected, uploaded]);

  // Fetch the selected pose on demand to avoid returning every point cloud.
  useEffect(() => {
    if (!picked) { setPose(null); return; }
    const epoch = viewEpoch.current;
    setPose(null);
    const controller = new AbortController();
    const query = "patch_id=" + encodeURIComponent(picked.patchId) + "&hit_id=" + picked.hitId;
    const path = jobId
      ? "jobs/" + encodeURIComponent(jobId) + "/pose?" + query
      : "targets/" + encodeURIComponent(selected) + "/pose?" + query;
    setPoseError("");
    get(path, controller.signal)
      .then((data) => { if (!controller.signal.aborted && epoch === viewEpoch.current) setPose(data); })
      .catch((err) => { if (!controller.signal.aborted && epoch === viewEpoch.current) setPoseError(err.message); });
    return () => controller.abort();
  }, [picked, jobId, selected]);

  // Load only the current upload, even before a motif search starts.
  useEffect(() => {
    setStructure(null);
    setStructureError("");
    if (!uploaded || !uploadId) return;
    const controller = new AbortController();
    fetch("/api/upload/" + encodeURIComponent(uploadId) + "/structure", { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("The upload preview is unavailable.");
        const text = await response.text();
        if (!controller.signal.aborted && uploadMode.current && activeUploadId.current === uploadId) {
          setStructure({ text, format: response.headers.get("x-structure-format") || "pdb" });
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted && activeUploadId.current === uploadId) setStructureError(err.message);
      });
    return () => controller.abort();
  }, [uploaded, uploadId]);

  const pick = (patchId, hitId) => {
    setPose(null);
    setPicked((current) =>
      current?.patchId === patchId && current?.hitId === hitId ? null : { patchId, hitId });
  };

  const clearResults = () => {
    setResult(null);
    setJobId(null);
    setPicked(null);
    setPose(null);
    setPoseError("");
    setError("");
  };

  const choose = (id) => {
    if (id === selected && !uploadMode.current) return;
    viewEpoch.current += 1;
    uploadMode.current = false;
    activeUploadId.current = null;
    setUploaded(false);
    setUploadId(null);
    setStructure(null);
    setStructureError("");
    setBusy(false);
    setUploadKey((key) => key + 1);
    clearResults();
    setSelected(id);
  };

  const startUpload = () => {
    viewEpoch.current += 1;
    uploadMode.current = true;
    activeUploadId.current = null;
    setUploaded(true);
    setUploadId(null);
    setStructure(null);
    setStructureError("");
    setBusy(false);
    clearResults();
  };

  const parsedUpload = (data) => {
    if (uploadMode.current) {
      activeUploadId.current = data.upload_id;
      setUploadId(data.upload_id);
    }
  };

  const showUpload = (data, id) => {
    if (!uploadMode.current) return;
    clearResults();
    setResult(data);
    setJobId(id);
  };

  const needle = query.trim().toLowerCase();
  const matches = targets.filter((target) => target.id.toLowerCase().includes(needle));
  const best = result?.best_candidate;
  const allRanked = result ? result.queries.flatMap((item) => item.hits.map((hit) => ({ ...hit, from: item.patch_id }))) : [];
  allRanked.sort((a, b) => a.score - b.score);
  // Show the top 50 across the whole surface; the patch view has the full groups.
  const ranked = allRanked.slice(0, 50);
  const pickedHit = picked
    ? allRanked.find((hit) => hit.from === picked.patchId && hit.id === picked.hitId)
    : null;
  // Default to the best candidate until a hit is selected.
  const shownGeometry = picked
    ? (pose?.query_patch_id === picked.patchId && pose?.candidate?.id === picked.hitId ? pose : null)
    : result?.geometry;
  const pickedSite = picked
    ? result?.queries.find((item) => item.patch_id === picked.patchId)?.site
    : null;

  return <main>
    <header>
      <h1>Pep Talk</h1>
      <p>Peptide fragment retrieval against a target protein surface.</p>
    </header>

    {error && <p role="alert">{error}</p>}

    <Upload key={uploadKey} onStart={startUpload} onParsed={parsedUpload}
            onResult={showUpload} onBusy={(value) => {
              if (value) clearResults();
              setBusy(value);
            }} />

    <div className="workspace">
      <nav className="panel" aria-label="Target registry">
        <h2>Target structures</h2>
        <input aria-label="Filter targets" placeholder="Filter by PDB ID" value={query}
               onChange={(event) => setQuery(event.target.value)} />
        {matches.map((target) => (
          <button key={target.id} aria-pressed={!uploaded && selected === target.id} onClick={() => choose(target.id)}>
            {target.id}
            <small> · {target.query_patches} patch{target.query_patches === 1 ? "" : "es"}</small>
          </button>
        ))}
        {!!targets.length && !matches.length && <p>No matching structure.</p>}
      </nav>

      {result ? <div className="results">
        <section className="panel">
          <div className="heading">
            <h2>{result.target_id} · {pickedHit ? "selected seed" : "best candidate"}
              {result.upload ? " (uploaded)" : ""}</h2>
            <span>{pickedHit
              ? <button className="link" onClick={() => setPicked(null)}>back to the best candidate</button>
              : "Drag to rotate"}</span>
          </div>
          {(pickedHit || best) ? <>
            <p className="sequence"><code>{(pickedHit || best).frag_sequence}</code></p>
            <p>
              fragment {(pickedHit || best).frag_length} aa from {(pickedHit || best).source_id}
              {" "}chain {(pickedHit || best).chain_id}
              {" · "}<code>{(pickedHit || best).fragment_id}</code>
              {pickedHit ? <> · posed against {pickedSite
                ? <>patch <strong>{pickedSite.chain_id} {pickedSite.center_residue}</strong> at{" "}
                    {pickedSite.center_xyz.join(", ")} Å</>
                : <code>{pickedHit.from}</code>}</> : null}
            </p>
          </> : <p>No candidate returned.</p>}
          {poseError && <p role="alert">{poseError}</p>}
          {structureError && uploaded && <p role="alert">{structureError}</p>}
          {(shownGeometry || (uploaded && structure))
            ? <Scene key={(pickedHit ? pickedHit.from + pickedHit.id : result.target_id)}
                     geometry={shownGeometry} structure={uploaded ? structure : null} />
            : <p role="status">Posing the seed…</p>}
          <dl>
            <Stat term="Re-rank score" value={(pickedHit || best)?.score?.toFixed(4) ?? "—"}
                  title="Embedding distance plus clash penalty, minus contact reward. Lower is better." />
            <Stat term="Embedding distance" value={(pickedHit || best)?._distance?.toFixed(4) ?? "—"}
                  title="Squared L2 between unit-norm patch embeddings." />
            <Stat term="Clashing point pairs" value={(pickedHit || best)?.clash_pairs ?? "—"}
                  title="Surface point pairs closer than 0.8 A after posing." />
            <Stat term="Closest approach"
                  value={(pickedHit || best) ? (pickedHit || best).min_distance + " Å" : "—"} />
            <Stat term="Vote margin"
                  value={result.votes_informative ? result.specificity_margin : "n/a"}
                  title={result.votes_informative
                    ? "Gap between the top two structures' vote counts."
                    : `This target contributes ${result.query_patch_count} query patch, so every candidate gets one vote. Voting needs several query patches per target.`} />
            <Stat term="Verification" value={result.verification.status}
                  title={result.verification.reason} />
          </dl>
        </section>

        {pickedHit && <FitPanel result={result} pose={pose} hit={pickedHit}
                                allRanked={allRanked} site={pickedSite} />}

        {result.queries.length > 1 && <PerPatch result={result} onPick={pick} picked={picked} />}

        {result.upload && <section className="panel">
          <h2>How this upload was processed</h2>
          <dl>
            <Stat term="Residues searched" value={result.query_extraction.residues_searched} />
            <Stat term="Surface points" value={result.query_extraction.surface_points} />
            <Stat term="Query patches" value={result.query_extraction.query_patches} />
            <Stat term="Points per patch" value={result.query_extraction.points_per_patch}
                  title="Same point budget and geodesic radius the library was built with, read from its own file metadata." />
            <Stat term="Query encoder" value={result.query_encoder.source}
                  title={result.query_encoder.trained ? "Trained checkpoint" : "Untrained descriptor"} />
            <Stat term="Extract" value={result.timings_seconds.extract + " s"} />
            <Stat term="Search" value={result.timings_seconds.search_and_rerank + " s"} />
          </dl>
          <p>{result.interpretation}</p>
        </section>}

        <section className="panel">
          <h2>Ranked candidate fragments</h2>
          <p className="muted">Pick a row to pose that seed against the structure.</p>
          <p>
            {ranked.length === allRanked.length
              ? `${ranked.length} candidates`
              : `top ${ranked.length} of ${allRanked.length} candidates`} from {result.library_rows} library patches
            {" · "}{result.index_type}
            {" · "}re-ranked by pose and clash
          </p>
          <table>
            <thead><tr>
              <th scope="col">#</th><th scope="col">Fragment sequence</th><th scope="col">Source</th>
              <th scope="col">Distance</th><th scope="col">Clashes</th><th scope="col">Score</th>
            </tr></thead>
            <tbody>
              {ranked.map((hit, index) => (
                <tr key={hit.from + "/" + hit.id}
                    className={picked?.patchId === hit.from && picked?.hitId === hit.id ? "picked" : undefined}
                    onClick={() => pick(hit.from, hit.id)}>
                  <td>{index + 1}</td>
                  <td><code className="seq">{hit.frag_sequence}</code></td>
                  <td>{hit.source_id}:{hit.chain_id}</td>
                  <td>{hit._distance.toFixed(4)}</td>
                  <td>{hit.clash_pairs}</td>
                  <td>{hit.score.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="panel">
          <h2>Consistency votes</h2>
          <p>
            Each query patch of the target casts one vote per candidate structure.
            {!result.votes_informative && <>
              {" "}<strong>Uninformative here:</strong> this target contributes only
              {" "}{result.query_patch_count} query patch in the 100-patch sample, so every
              candidate ties at one vote.
            </>}
          </p>
          <table>
            <thead><tr>
              <th scope="col">Structure</th><th scope="col">Votes</th><th scope="col">Best score</th>
            </tr></thead>
            <tbody>
              {result.consistency_votes.slice(0, 10).map(({ group, votes, best_score }) => (
                <tr key={group}><td>{group}</td><td>{votes}</td><td>{best_score.toFixed(4)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      </div> : uploaded ? <section className="panel">
        <h2>Uploaded protein</h2>
        {structureError && <p role="alert">{structureError}</p>}
        {structure && <Scene structure={structure} />}
        {!structure && uploadId && !structureError && <p role="status">Loading structure…</p>}
        {busy && <p role="status">Searching the upload…</p>}
        {!busy && structure && <p>Select chains and find motifs to search this protein.</p>}
      </section> : !error && (selected
        ? <p role="status">Searching…</p>
        : <p>Upload a protein or select a target.</p>)}
    </div>
  </main>;
}
