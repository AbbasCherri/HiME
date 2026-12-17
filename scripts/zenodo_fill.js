// Run in the browser console on https://zenodo.org/uploads/<draft id> while signed in.
// 1) checks the draft's files, 2) fills the metadata through the same API the web form uses, 3) shows a banner. Publishes nothing.
(async () => {
  const id = location.pathname.split('/').pop();
  const csrf = (document.cookie.match(/(?:^|; )csrftoken=([^;]+)/) || [])[1];
  const H = {'Accept': 'application/vnd.inveniordm.v1+json', 'Content-Type': 'application/json'};
  if (csrf) H['X-CSRFToken'] = decodeURIComponent(csrf);
  const banner = (text, ok) => {
    let d = document.getElementById('zfill');
    if (!d) { d = document.createElement('div'); d.id = 'zfill'; document.body.prepend(d); }
    d.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:999999;padding:12px;font:15px monospace;white-space:pre-wrap;color:#fff;background:' + (ok ? '#146c2e' : '#a01818');
    d.textContent = text;
  };
  try {
    const dr = await (await fetch('/api/records/' + id + '/draft', {headers: H, credentials: 'same-origin'})).json();
    const fr = await (await fetch('/api/records/' + id + '/draft/files', {headers: H, credentials: 'same-origin'})).json();
    const files = (fr.entries || []).map(f => f.key + ' ' + f.size + ' ' + f.status);
    const want = ['grid_v2.tgz', 'paper_v3.tgz', 'paper_v2r.tgz', 'analysis_v3.tgz', 'hime_freeze-v3_source.tgz', 'hime_main_source.tgz', 'SHA256SUMS'];
    const have = (fr.entries || []).map(f => f.key);
    const missing = want.filter(w => !have.includes(w));
    if (missing.length) {
      banner('FILES PROBLEM - nothing changed\nmissing: ' + missing.join(', ') + '\n' + files.join('\n'), false);
      return;
    }
    const desc = '<p>Results and code for the HiME v3 study of UAV-assisted hierarchical federated learning with importance-weighted client sampling, on the building-damage labels of the 2024 Noto Peninsula earthquake. The study was preregistered and frozen at git tag freeze-v3 before any v3 test seed was read (docs/PREREGISTRATION_V3.md).</p>' +
      '<p>It compares HiME-3 with eleven tuned federated baselines at equal communication bytes, over 17,560 runs on 40 test seeds (7000-7019 and 8000-8019), with robustness axes (client dropout, stragglers, UAV count, channel, path loss, availability, backhaul), a UAV energy model, sparse-positive and tight-budget regimes, and degraded-imagery conditions.</p>' +
      '<p>Preregistered outcomes: the equal-bytes advantage over the best tuned baseline holds in the default and tight-budget settings in both test roles (criterion G5, passed). Fusion beats the image expert by 0.02 or more in no preregistered imagery condition in both roles (criterion G6, failed). The preregistered framing rule therefore gives a method paper.</p>' +
      '<p>Contents: v2 run records with provenance and manifests (grid_v2), paper tables and figures (paper_v3, whose tables/all_runs.csv lists the metrics of every v3 run, and paper_v2r), the preregistered analysis tables (analysis_v3), and the source code at the freeze tag and at the final commit, with SHA256SUMS. The raw v3 run-record archive grid_v3.tgz (26 MB, listed in SHA256SUMS) could not be uploaded with this version and will be added as a new version of this record. The seed overlays (splits and client partitions for seeds 5000-6019 and 7000-8019) are in the Hugging Face dataset repository AbbasABC/HiME-dataset under overlays/. Re-running the study needs the dataset, GPU embeddings and access to the gated DINOv3 weights (see docs/REVIEWER.md in the source archive). Independent reproduction has not been performed.</p>';
    const md = Object.assign({}, dr.metadata, {
      resource_type: {id: 'dataset'},
      title: 'HiME v3: results and code for hierarchical UAV-assisted federated learning on 2024 Noto earthquake building damage',
      publication_date: new Date().toISOString().slice(0, 10),
      creators: [{person_or_org: {type: 'personal', family_name: 'Cherri', given_name: 'Abbas'}}],
      description: desc,
      rights: [{id: 'cc-by-4.0'}],
      version: 'v3',
      languages: [{id: 'eng'}],
      subjects: ['federated learning', 'UAV', 'multimodal', 'building damage', 'earthquake', 'reproducibility', 'preregistration', 'importance sampling'].map(s => ({subject: s})),
      related_identifiers: [
        {identifier: 'https://github.com/AbbasCherri/HiME', scheme: 'url', relation_type: {id: 'issupplementto'}, resource_type: {id: 'software'}},
        {identifier: 'https://huggingface.co/datasets/AbbasABC/HiME-dataset', scheme: 'url', relation_type: {id: 'issupplementedby'}, resource_type: {id: 'dataset'}}
      ],
      additional_descriptions: [{description: 'The raw v3 run-record archive grid_v3.tgz is not part of this version (upload failed); it will follow as a new version. Gate D (independent reproduction) was not performed. The environment is not pinned by a lock file; a fresh install of the source reproduced all 19 paper tables bit-identically from the saved runs.', type: {id: 'notes'}}]
    });
    const put = await fetch('/api/records/' + id + '/draft', {method: 'PUT', headers: H, credentials: 'same-origin', body: JSON.stringify(Object.assign({}, dr, {metadata: md, pids: {}}))});
    const res = await put.json();
    const ok = put.status === 200 && !(res.errors && res.errors.length);
    banner((ok ? 'DRAFT FILLED (not published)' : 'PUT FAILED ' + put.status) + '\nfiles: ' + files.length + '\n' + files.join('\n') + '\ntitle: ' + (res.metadata && res.metadata.title) + '\ncreators: ' + JSON.stringify(res.metadata && res.metadata.creators) + '\nlicence: ' + JSON.stringify(res.metadata && res.metadata.rights && res.metadata.rights.map(r => r.id)) + '\nerrors: ' + JSON.stringify(res.errors || res.message || null).slice(0, 600), ok);
  } catch (e) {
    banner('SCRIPT ERROR ' + e, false);
  }
})();
