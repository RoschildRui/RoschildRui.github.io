---
layout: null
---
(() => {
  if (location.origin !== 'https://roschildrui.github.io' || window.top !== window) return;
  if (document.currentScript.hasAttribute('data-standalone')) {
    // Ignore the document that is about to redirect to its translated edition.
    let lang;
    try { lang = localStorage.getItem('lang'); } catch {}
    if ((lang === 'zh') !== document.documentElement.lang.startsWith('zh')) return;
  }

  const endpoint = 'https://ruipersonalweb.roschildrui.com/visits';
  const options = { credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error' };
  const timeout = () => window.AbortSignal?.timeout?.(8000);
  let sent;
  function count() {
    if (document.visibilityState !== 'visible' || sent) return;
    document.removeEventListener('visibilitychange', count);
    if (navigator.globalPrivacyControl || navigator.doNotTrack === '1') return;
    sent = fetch(endpoint, { ...options, method: 'POST', keepalive: true, signal: timeout() }).catch(() => {});
  }
  document.addEventListener('visibilitychange', count);
  count();

  const panel = document.getElementById('visitors');
  if (!panel) return;
  const points = {{ site.data.region_points | jsonify }};
  const map = panel.querySelector('.visit-points');
  const tooltip = panel.querySelector('.visit-tooltip');
  const list = panel.querySelector('.visit-regions');
  const zh = () => document.documentElement.lang.startsWith('zh');
  let data, active, visible = false, busy = false;

  function clear() {
    active?.forEach(el => el.classList.remove('active'));
    active = null;
    tooltip.hidden = true;
  }
  function render() {
    if (!data) return;
    const locale = zh() ? 'zh-CN' : 'en';
    const names = typeof Intl.DisplayNames === 'function' && new Intl.DisplayNames(locale,{type:'region'});
    const number = n => n.toLocaleString(locale);
    document.getElementById('visit-views').textContent = number(data.views);
    document.getElementById('visit-ips').textContent = number(data.regions.reduce((sum,r) => sum+r.n,0));
    clear();
    map.replaceChildren();
    list.replaceChildren();
    if (!data.regions.length) list.textContent = zh() ? '近 30 天暂无访问' : 'No visits in the last 30 days';
    for (const {code,n} of data.regions) {
      const label = document.createElement('button');
      label.type = 'button';
      label.textContent = (names ? names.of(code) : code) + ' · ' + number(n);
      list.append(label);
      if (!points[code]) {
        label.disabled = true;
        continue;
      }
      const [x,y] = points[code];
      const dot = document.createElement('span');
      dot.className = 'visit-point';
      dot.style.left = x/720*100 + '%';
      dot.style.top = y/314*100 + '%';
      dot.style.setProperty('--size', Math.min(16, 8 + 1.4*Math.log2(n)) + 'px');
      map.prepend(dot);
      const pair = [label,dot];
      function show() {
        clear();
        active = pair;
        pair.forEach(el => el.classList.add('active'));
        tooltip.textContent = label.textContent;
        tooltip.hidden = false;
        const half = tooltip.offsetWidth / 2;
        const width = map.parentElement.clientWidth;
        tooltip.style.left = Math.max(half, Math.min(width-half, x/720*width)) + 'px';
        tooltip.style.top = 'calc(' + dot.style.top + ' - 14px)';
      }
      for (const el of pair) {
        el.addEventListener('mouseenter', show);
        el.addEventListener('mouseleave', clear);
        el.addEventListener('click', show);
      }
      label.addEventListener('focus', show);
      label.addEventListener('blur', clear);
    }
  }
  async function refresh() {
    if (!visible || busy || document.visibilityState !== 'visible') return;
    busy = true;
    try {
      await sent;
      const response = await fetch(endpoint, {...options, signal: timeout()});
      if (!response.ok) throw Error();
      const next = await response.json();
      if (JSON.stringify(next) !== JSON.stringify(data)) {
        data = next;
        render();
      }
    } catch {
      if (!data) list.textContent = zh() ? '暂时无法加载统计' : 'Statistics unavailable';
    } finally { busy = false; }
  }
  new MutationObserver(render).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    refresh();
  }).observe(panel);
  document.addEventListener('visibilitychange', refresh);
  document.addEventListener('click', e => { if (!panel.contains(e.target)) clear(); });
  document.addEventListener('keydown', e => { if (e.key === 'Escape') clear(); });
  setInterval(refresh, 30000);
})();
