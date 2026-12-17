// Run in the browser console on the filled Zenodo draft page. Publishes the draft (permanent) and shows the DOI in a banner.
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
    const fr = await (await fetch('/api/records/' + id + '/draft/files', {headers: H, credentials: 'same-origin'})).json();
    for (const f of (fr.entries || [])) {                       // drop half-finished uploads so the publish cannot trip on them
      if (f.status !== 'completed') await fetch('/api/records/' + id + '/draft/files/' + f.key, {method: 'DELETE', headers: H, credentials: 'same-origin'});
    }
    const dr = await (await fetch('/api/records/' + id + '/draft', {headers: H, credentials: 'same-origin'})).json();
    const m = dr.metadata || {};
    const ready = m.title && m.title.indexOf('HiME v3') === 0 && m.description && m.creators && m.creators.length && m.rights && m.rights.length && m.resource_type && m.resource_type.id === 'dataset';
    if (!ready) { banner('NOT PUBLISHED - draft is not filled as expected\n' + JSON.stringify(m).slice(0, 500), false); return; }
    const p = await fetch('/api/records/' + id + '/draft/actions/publish', {method: 'POST', headers: H, credentials: 'same-origin'});
    const res = await p.json();
    const doi = res.pids && res.pids.doi && res.pids.doi.identifier;
    banner((p.status < 300 ? 'PUBLISHED' : 'PUBLISH FAILED ' + p.status) + '\nDOI: ' + doi + '\nrecord: ' + (res.links && res.links.self_html) + '\n' + (p.status < 300 ? '' : JSON.stringify(res).slice(0, 600)), p.status < 300);
  } catch (e) {
    banner('SCRIPT ERROR ' + e, false);
  }
})();
