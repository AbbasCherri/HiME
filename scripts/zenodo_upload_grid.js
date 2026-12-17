// Run in the browser on the Zenodo draft page (signed in) while scripts/serve_zenodo.py is running on the same machine.
// Uploads grid_v3.tgz into the draft through Zenodo's file API (create entry, upload content, commit) and shows a banner.
(async () => {
  const id = location.pathname.split('/').pop();
  const key = 'grid_v3.tgz';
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
    banner('fetching ' + key + ' from the local server...', true);
    const r = await fetch('http://127.0.0.1:8765/' + key);
    if (!r.ok) { banner('LOCAL FETCH FAILED ' + r.status, false); return; }
    const blob = await r.blob();
    banner('fetched ' + blob.size + ' bytes; creating the file entry...', true);
    const base = '/api/records/' + id + '/draft/files';
    let c = await fetch(base, {method: 'POST', headers: H, credentials: 'same-origin', body: JSON.stringify([{key: key}])});
    if (c.status === 400 || c.status === 409) {
      await fetch(base + '/' + key, {method: 'DELETE', headers: H, credentials: 'same-origin'});
      c = await fetch(base, {method: 'POST', headers: H, credentials: 'same-origin', body: JSON.stringify([{key: key}])});
    }
    if (c.status >= 300) { banner('CREATE ENTRY FAILED ' + c.status + ' ' + (await c.text()).slice(0, 400), false); return; }
    banner('uploading ' + blob.size + ' bytes...', true);
    const up = await fetch(base + '/' + key + '/content', {method: 'PUT', credentials: 'same-origin', headers: {'Content-Type': 'application/octet-stream', 'X-CSRFToken': decodeURIComponent(csrf || '')}, body: blob});
    if (up.status >= 300) { banner('UPLOAD FAILED ' + up.status + ' ' + (await up.text()).slice(0, 400), false); return; }
    const cm = await fetch(base + '/' + key + '/commit', {method: 'POST', headers: H, credentials: 'same-origin'});
    const res = await cm.json();
    banner((cm.status < 300 ? 'UPLOADED ' : 'COMMIT FAILED ' + cm.status + ' ') + key + '\nsize: ' + (res.size || blob.size) + '\nstatus: ' + res.status + '\nchecksum: ' + res.checksum, cm.status < 300);
  } catch (e) {
    banner('SCRIPT ERROR ' + e, false);
  }
})();
