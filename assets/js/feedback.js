---
layout: null
---
(() => {
  const hosts = [...document.querySelectorAll('.feedback[data-thread]')];
  if (!hosts.length) return;
  const url = 'https://ruipersonalweb.roschildrui.com/v1';
  const root = document.documentElement;
  const t = (zh, en) => root.lang.startsWith('zh') ? zh : en;
  const groups = {{ site.data.reactions | jsonify }};
  const entries = groups.flatMap(group => group[2]);
  const symbol = entry => entry.split(' ')[0];
  const emojis = new Set(entries.map(symbol));
  let recent = [];
  try {
    recent = JSON.parse(localStorage.getItem('feedback.recent') || '[]')
      .filter(emoji => emojis.has(emoji)).slice(0, 6);
  } catch {}

  // Keep the random guest key in this browser. Only send it to the feedback API.
  const newKey = () => Array.from(crypto.getRandomValues(new Uint8Array(32)),
    b => b.toString(16).padStart(2, '0')).join('');
  let guest, nickname = '';
  try {
    guest = localStorage.getItem('feedback.guest');
    if (!/^[a-f0-9]{64}$/.test(guest)) {
      guest = newKey();
      localStorage.setItem('feedback.guest', guest);
    }
    nickname = localStorage.getItem('feedback.name') || '';
  } catch { guest ||= newKey(); }

  async function request(op, fields) {
    const response = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ op, guest, ...fields }),
      credentials: 'omit', redirect: 'error', signal: AbortSignal.timeout(15000)
    });
    if (!response.ok) throw response.status;
    return response.json();
  }

  const icons = {
    like: '<path d="M7 10v11H3V10h4Zm0 0 4-5 1-3c3 0 3 3 2 7h5a2 2 0 0 1 2 2.5l-1.6 7.6A2.4 2.4 0 0 1 17 21H7"/>',
    add: '<path d="M21 12a9 9 0 1 1-9-9M8 14a5 5 0 0 0 8 0M9 10h.1m5.9 0h.1M19 2v6m-3-3h6"/>',
    comment: '<path d="M21 11.5a9 8.5 0 0 1-9 8.5 11 11 0 0 1-4-.8L3 21l1.5-5A8.5 8.5 0 0 1 3 11.5a9 8.5 0 0 1 18 0Z"/>'
  };
  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text != null) node.textContent = text;
    return node;
  }
  function button(label, action, icon) {
    const b = el('button', icon ? 'fb-' + icon : '');
    b.type = 'button';
    if (icon) b.innerHTML = '<svg aria-hidden="true" viewBox="0 0 24 24" stroke-linejoin="round" stroke-linecap="round">' + icons[icon] + '</svg>';
    b.append(label);
    b.onclick = () => {
      if (!b.closest('[aria-busy="true"]')) action();
    };
    return b;
  }

  let activePicker;
  function closePicker(focus) {
    if (!activePicker) return;
    const { box, trigger } = activePicker;
    box.remove();
    trigger.setAttribute('aria-expanded', 'false');
    if (focus) trigger.focus();
    activePicker = null;
  }
  document.addEventListener('click', e => {
    if (activePicker && !activePicker.trigger.contains(e.target) && !activePicker.box.contains(e.target)) closePicker();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closePicker(true);
  });

  function openPicker(row, trigger, mine, toggle) {
    const alreadyOpen = activePicker?.trigger === trigger;
    closePicker();
    if (alreadyOpen) return;
    const box = el('div', 'fb-picker');
    box.setAttribute('role', 'group');
    box.setAttribute('aria-label', trigger.title);
    const search = el('input');
    search.type = 'search';
    search.placeholder = t('搜索表情', 'Search emoji');
    search.setAttribute('aria-label', search.placeholder);
    const categories = el('div', 'fb-categories');
    const choices = el('div', 'fb-choices');
    let selected = 0;
    function grid(title, items) {
      const heading = el('div', 'fb-label', title);
      const cells = el('div', 'fb-grid');
      for (const entry of items) {
        const emoji = symbol(entry);
        const choice = button(emoji, () => toggle(emoji));
        choice.title = entry.slice(emoji.length + 1);
        choice.setAttribute('aria-pressed', mine(emoji));
        cells.append(choice);
      }
      choices.append(heading, cells);
    }
    function draw() {
      choices.replaceChildren();
      const q = search.value.trim().toLowerCase();
      [...categories.children].forEach((b, i) => b.setAttribute('aria-pressed', !q && i === selected));
      if (q) {
        const matches = entries.filter(s => s.toLowerCase().includes(q));
        grid(matches.length ? t('搜索结果', 'Results') : t('没找到表情', 'No matches'), matches);
      } else {
        if (selected === 0 && recent.length) {
          grid(t('最近使用', 'Recently used'), recent.map(e => entries.find(s => symbol(s) === e)));
        }
        const [zh, en, items] = groups[selected];
        grid(t(zh, en), items);
      }
      choices.scrollTop = 0;
    }
    groups.forEach(([zh, en, items], i) => {
      const tab = button(symbol(items[0]), () => {
        selected = i;
        search.value = '';
        draw();
      });
      tab.title = t(zh, en);
      tab.setAttribute('aria-label', tab.title);
      categories.append(tab);
    });
    search.oninput = draw;
    box.append(search, categories, choices);
    draw();
    trigger.setAttribute('aria-expanded', 'true');
    row.after(box);
    activePicker = { box, trigger };
    if (matchMedia('(pointer: fine)').matches) search.focus({preventScroll:true});
    box.scrollIntoView({block:'nearest', behavior:'instant'});
  }

  function createThread(host, summary) {
    const thread = host.dataset.thread;
    const bar = el('div', 'fb-bar');
    const panel = el('div', 'fb-panel');
    const form = el('form');
    const body = el('textarea');
    body.required = true;
    body.rows = 2;
    body.maxLength = 1500;
    const name = el('input');
    name.autocomplete = 'nickname';
    name.maxLength = 32;
    name.value = nickname;
    const controls = el('div', 'fb-controls');
    const submit = el('button');
    submit.type = 'submit';
    controls.append(name, submit);
    form.append(body, controls);
    const list = el('div', 'fb-list');
    const more = button('', loadComments);
    const status = el('div', 'fb-status');
    status.setAttribute('role', 'status');
    panel.hidden = more.hidden = true;
    panel.append(form, list, more);
    host.replaceChildren(bar, panel, status);
    let comments = [], loaded = false, busy = false;

    async function run(task) {
      if (busy) return;
      busy = true;
      status.replaceChildren();
      host.setAttribute('aria-busy', 'true');
      submit.disabled = more.disabled = true;
      const timer = setTimeout(() => { status.textContent = t('请稍候…', 'One moment…'); }, 400);
      try {
        await task();
        status.replaceChildren();
      } catch (error) {
        if (error === 429) status.textContent = t('操作太频繁，请稍后再试。', 'Please wait a bit before trying again.');
        else if (error === 404) status.textContent = t('评论已删除，请刷新页面。', 'Comment removed. Refresh the page.');
        else status.textContent = t('请求未完成，请稍后重试。', 'Request failed. Please try again.');
      } finally {
        clearTimeout(timer);
        busy = false;
        host.removeAttribute('aria-busy');
        submit.disabled = more.disabled = false;
      }
    }

    function drawBar(row, item) {
      const reactions = item.reactions;
      const mine = emoji => !!reactions.find(r => r.emoji === emoji)?.mine;
      const toggle = emoji => {
        closePicker(true);
        run(async () => {
          const on = !mine(emoji);
          item.reactions = await request('react', { thread, id: item.id || 0, emoji, on });
          if (on) {
            recent = [emoji, ...recent.filter(e => e !== emoji)].slice(0, 6);
            try { localStorage.setItem('feedback.recent', JSON.stringify(recent)); } catch {}
          }
          const focus = row.contains(document.activeElement);
          drawBar(row, item);
          if (focus) (row.querySelector('[data-emoji="' + emoji + '"]') || row.querySelector('.fb-add')).focus({preventScroll:true});
        });
      };
      row.replaceChildren();
      const likes = reactions.find(r => r.emoji === '👍')?.count;
      const like = button(likes || t('赞', 'Like'), () => toggle('👍'), 'like');
      like.dataset.emoji = '👍';
      like.setAttribute('aria-label', t('点赞', 'Like') + ' ' + (likes || 0));
      like.setAttribute('aria-pressed', mine('👍'));
      row.append(like);
      for (const reaction of reactions) {
        const { emoji, count } = reaction;
        if (emoji === '👍' || !emojis.has(emoji)) continue;
        const chip = button('', () => toggle(emoji));
        chip.dataset.emoji = emoji;
        chip.append(el('span', 'fb-emoji', emoji), String(count));
        chip.setAttribute('aria-pressed', mine(emoji));
        row.append(chip);
      }
      const add = button('', () => openPicker(row, add, mine, toggle), 'add');
      add.title = t('添加表情', 'Add reaction');
      add.setAttribute('aria-label', add.title);
      add.setAttribute('aria-expanded', 'false');
      row.append(add);
      if (item.id) return;
      const comment = button(t('评论', 'Comments') + (summary.count ? ' ' + summary.count : ''), () => {
        panel.hidden = !panel.hidden;
        comment.setAttribute('aria-expanded', !panel.hidden);
        if (!panel.hidden && !loaded) loadComments();
      }, 'comment');
      comment.setAttribute('aria-expanded', !panel.hidden);
      row.append(comment);
    }

    function loadComments() {
      run(async () => {
        const page = await request('comments', { thread, before: comments.at(-1)?.id });
        comments.push(...page.items);
        more.hidden = !page.more;
        loaded = true;
        drawComments();
      });
    }
    function drawComments() {
      list.replaceChildren();
      for (const item of comments) {
        const entry = el('div', 'fb-entry');
        const byline = el('div', 'fb-byline');
        const date = new Date(item.created);
        const time = el('time', '', date.toLocaleString(root.lang, {dateStyle:'medium', timeStyle:'short'}));
        time.dateTime = date.toISOString();
        byline.append(el('strong', '', item.name || t('访客', 'Guest')), time);
        if (item.mine) {
          const remove = button(t('删除', 'Delete'), () => {
            if (!confirm(t('删除这条评论？', 'Delete this comment?'))) return;
            run(async () => {
              const result = await request('delete', { thread, id:item.id });
              comments = comments.filter(c => c.id !== item.id);
              summary.count = result.count;
              render();
            });
          });
          remove.className = 'fb-remove';
          byline.append(remove);
        }
        const row = el('div', 'fb-bar');
        drawBar(row, item);
        entry.append(byline, el('div', 'fb-message', item.body), row);
        list.append(entry);
      }
    }
    form.onsubmit = e => {
      e.preventDefault();
      if (!body.value.trim()) return body.focus();
      run(async () => {
        const message = body.value.trim();
        const item = await request('comment', { thread, name:name.value.trim(), body:message });
        if (body.value.trim() === message) body.value = '';
        nickname = item.name;
        try { localStorage.setItem('feedback.name', nickname); } catch {}
        comments.unshift(item);
        summary.count = item.count;
        render();
      });
    };
    function render() {
      closePicker();
      body.placeholder = t('写下你的评论…', 'Write a comment…');
      name.placeholder = t('昵称（选填）', 'Name (optional)');
      for (const field of [body,name]) field.setAttribute('aria-label',field.placeholder);
      submit.textContent = t('发表评论', 'Post comment');
      more.textContent = t('加载更多评论', 'Load more comments');
      drawBar(bar, summary);
      drawComments();
    }
    render();
    new MutationObserver(render).observe(root, {attributes:true, attributeFilter:['lang']});
  }

  async function load(group) {
    try {
      const data = await request('list', { threads:group.map(h => h.dataset.thread) });
      group.forEach((host,i) => createThread(host,data[i]));
    } catch {
      for (const host of group) {
        const retry = button(t('互动加载失败，重试', 'Retry loading reactions and comments'), () => {
          retry.disabled = true;
          load([host]);
        });
        host.replaceChildren(retry);
      }
    }
  }
  for (let i=0; i<hosts.length; i+=40) load(hosts.slice(i,i+40));
})();
