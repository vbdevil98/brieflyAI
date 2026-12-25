/* One story: its summary, the tools around it and the discussion. */
(function () {
  'use strict';
  var B = window.BrieflyAI, $ = B.$, $$ = B.$$, story = $('.story');
  if (!story) { return; }
  var id = story.dataset.id, title = $('h1', story).textContent.trim();

  /* Up next: the biggest story this reader has not opened yet */
  (function () {
    var cards = $$('.next-up'), read = B.recent.all().map(function (r) { return r.url; });
    var fresh = cards.filter(function (c) { return read.indexOf(c.pathname) < 0; })[0];
    if (fresh) { cards.forEach(function (c) { c.hidden = c !== fresh; }); }
  })();
  B.recent.add({ url: location.pathname, title: title, source: story.dataset.source });

  /* A locked story that is shown again from memory, after the pass was opened, asks the server once more. */
  if (story.hasAttribute('data-locked')) { addEventListener('pageshow', function (e) { if (e.persisted) { location.reload(); } }); }

  /* Counted only when a person has it open for a few seconds; robots that fetch pages are not readers. */
  function told() {
    fetch('/api/seen/' + id, { method: 'POST', keepalive: true }).then(function (r) { return r.status === 200 ? r.json() : null; }).then(function (d) {
      if (!d) { return; }
      var n = d.left === 1 ? '1 more' : d.left + ' more';
      B.say(d.older ? (d.left ? 'An older story. ' + n + ' this month without the pass.' : 'That was your last free older story this month.') : (d.left ? n + ' full ' + (d.left === 1 ? 'story' : 'stories') + ' today without the pass.' : 'That was your last free story today.'), 6);
    }).catch(function () { /* only a number */ });
  }
  var timer, count = function () { clearTimeout(timer); if (!document.hidden) { timer = setTimeout(function () { document.removeEventListener('visibilitychange', count); told(); }, 4000); } };
  if (!story.hasAttribute('data-locked')) { B.alive(function () { document.addEventListener('visibilitychange', count); count(); }); }

  /* --- The AI summary, when it is still being written --- */
  (function () {
    var box = $('#writing');
    if (!box) { return; }
    var words = $('p', box), tries = 0;
    function show(a) {
      var said = document.createElement('div'); said.className = 'said'; said.id = 'in-english'; said.dataset.title = title;
      var p = document.createElement('p'), key = document.createElement('mark'), rest = document.createElement('span'), list = document.createElement('ul'), head = document.createElement('h3');
      p.className = 'answer sweep'; key.textContent = a.key_fact || a.groq_summary; p.appendChild(key);
      if (a.rest) { rest.className = 'rest'; rest.textContent = ' ' + a.rest; p.appendChild(rest); }
      list.className = 'takes';
      head.className = 'takes-title'; head.textContent = 'Key takeaways';
      (a.groq_takeaways || []).forEach(function (t) { var li = document.createElement('li'), words = document.createElement('span'); words.textContent = String(t); li.appendChild(B.icon('check-circle-fill')); li.appendChild(words); list.appendChild(li); });
      var blurb = $('#blurb'); if (blurb) { blurb.remove(); }
      said.appendChild(p); if (list.children.length) { said.appendChild(head); said.appendChild(list); }
      box.replaceWith(said);
      var by = $('#by-ai'); if (by) { by.hidden = false; }
      var hindi = $('[data-hindi]'); if (hindi) { hindi.hidden = false; if (B.store.get('lang') === 'hi') { hindi.click(); } }
    }
    function stop(text) { $$('.writing-bar', box).forEach(function (b) { b.remove(); }); words.textContent = text; }
    function load() {
      tries++;
      fetch('/get_article_content/' + id + (B.isAlive() ? '?by=hand' : ''), { headers: { Accept: 'application/json' } }).then(function (r) { return r.json(); }).then(function (d) {
        if (d.status === 'ready' && d.groq_analysis) { show(d.groq_analysis); }
        else if (d.status === 'pending' && tries < 16) {
          if (tries === 4) { words.textContent = 'Many people are reading right now. Your summary is in the queue.'; }
          setTimeout(load, (tries < 4 ? Math.min(30, d.retry_after || 5) : 15) * 1000);
        } else if (d.status === 'pending') { stop('The summary is taking longer than usual. Try again in a few minutes, or read the original now.'); }
        else if (d.hand) { B.alive(load); }
        else if (d.closed) { stop(story.dataset.source + ' does not let our AI read its stories. ' + ($('#blurb') ? 'Its own words are below, and the full story is one tap away.' : 'The full story is one tap away.')); }
        else { stop('There is no summary for this one. The original has the full story, one tap away.'); }
      }).catch(function () { stop('The summary could not be loaded. Check your connection and refresh the page.'); });
    }
    /* On a computer, robots open dozens of stories at once and leave within seconds. A person moves the mouse at once. */
    var begun = false, begin = function () { if (!begun) { begun = true; load(); } };
    if (matchMedia('(pointer: coarse)').matches) { begin(); } else { B.alive(begin); setTimeout(begin, 6000); }
  })();

  /* --- Listen --- */
  (function () {
    var b = $('[data-listen]');
    if (!b || !('speechSynthesis' in window)) { return; }
    b.hidden = false;
    function set(on) { b.setAttribute('aria-pressed', String(on)); $('span', b).textContent = on ? 'Stop' : 'Listen'; $('use', b).setAttribute('href', document.body.dataset.icons + (on ? '#stop' : '#headphones')); }
    b.addEventListener('click', function () {
      if (b.getAttribute('aria-pressed') === 'true') { speechSynthesis.cancel(); set(false); return; }
      var text = [$('h1', story).textContent.trim()].concat($$('.answer, .takes li, .full-text', story).filter(function (el) { return !el.closest('[hidden]'); }).map(function (el) { return el.textContent.trim(); })).join('. ');
      var u = new SpeechSynthesisUtterance(text); u.lang = story.dataset.lang === 'hi' ? 'hi-IN' : 'en-IN'; B.track('listen', { content_type: 'article' }); u.onend = u.onerror = function () { set(false); };
      speechSynthesis.cancel(); speechSynthesis.speak(u); set(true);
    });
    addEventListener('pagehide', function () { speechSynthesis.cancel(); });
  })();

  /* --- The same summary in Hindi, made the first time somebody asks --- */
  (function () {
    var b = $('[data-hindi]'); if (!b) { return; }
    var words = $('span', b), h1 = $('h1', story), wa = $('.actions .btn-whatsapp'), plain = wa && wa.href;
    function make(d) {
      var box = document.createElement('div'), p = document.createElement('p'), key = document.createElement('mark'), by = document.createElement('p');
      box.className = 'said'; box.id = 'in-hindi'; box.lang = 'hi'; box.dataset.title = d.title; box.hidden = true;
      p.className = 'answer sweep'; key.textContent = d.key_fact; p.appendChild(key); if (d.rest) { var rest = document.createElement('span'); rest.className = 'rest'; rest.textContent = ' ' + d.rest; p.appendChild(rest); } box.appendChild(p);
      if (d.points && d.points.length) {
        var head = document.createElement('h3'), list = document.createElement('ul'); head.className = 'takes-title'; head.textContent = 'मुख्य बातें'; list.className = 'takes';
        d.points.forEach(function (t) { var li = document.createElement('li'), s = document.createElement('span'); s.textContent = t; li.appendChild(B.icon('check-circle-fill')); li.appendChild(s); list.appendChild(li); });
        box.appendChild(head); box.appendChild(list);
      }
      by.className = 'byline'; by.textContent = 'AI ने ' + story.dataset.source + ' की रिपोर्ट से सारांश लिखा और उसका हिंदी में अनुवाद किया। इसमें गलती हो सकती है।'; box.appendChild(by);
      $('#in-english').before(box);
    }
    function turn(hindi) {
      var hi = $('#in-hindi'), en = $('#in-english'), by = $('#by-ai');
      if ('speechSynthesis' in window && speechSynthesis.speaking) { $('.ai [data-listen]').click(); }
      hi.hidden = !hindi; en.hidden = hindi; if (by) { by.hidden = hindi; }
      h1.textContent = (hindi ? hi : en).dataset.title; if (hindi) { h1.lang = 'hi'; story.dataset.lang = 'hi'; } else { h1.removeAttribute('lang'); delete story.dataset.lang; }
      words.textContent = hindi ? 'English' : 'हिंदी'; words.lang = hindi ? 'en' : 'hi'; b.setAttribute('aria-pressed', String(hindi));
      if (wa) { wa.href = hindi ? 'https://wa.me/?text=' + encodeURIComponent('*' + hi.dataset.title + '*\n' + $('mark', hi).textContent + '\n' + location.origin + location.pathname + '?hl=hi') : plain; }
      B.store.set('lang', hindi ? 'hi' : 'en');
      history.replaceState(history.state, '', location.pathname + (hindi ? '?hl=hi' : '') + location.hash);
    }
    function ask(tries) {
      return fetch('/api/hindi/' + id, { method: 'POST', headers: { Accept: 'application/json' } }).then(function (r) { return r.json(); }).then(function (d) {
        if (d.status === 'ready') { return d; }
        if (d.status === 'pending' && tries < 4) { return new Promise(function (ok) { setTimeout(ok, 3000); }).then(function () { return ask(tries + 1); }); }
        throw new Error(d.status === 'busy' ? 'Hindi is resting for a few minutes. Please try again later.' : 'There is no good Hindi version of this story.');
      }, function () { throw new Error('No connection. Check your internet and try again.'); });
    }
    b.addEventListener('click', function () {
      if (story.dataset.lang === 'hi') { turn(false); return; }
      B.track('read_in_hindi', { item_id: id });
      if ($('#in-hindi')) { turn(true); return; }
      b.setAttribute('aria-busy', 'true');
      ask(0).then(function (d) { make(d); turn(true); }).catch(function (e) { B.say(e.message); }).finally(function () { b.removeAttribute('aria-busy'); });
    });
    if (story.dataset.lang === 'hi') { if (wa) { wa.href = 'https://wa.me/?text=' + encodeURIComponent('*' + $('#in-hindi').dataset.title + '*\n' + $('#in-hindi mark').textContent + '\n' + location.href); plain = 'https://wa.me/?text=' + encodeURIComponent('*' + $('#in-english').dataset.title + '*\n' + location.origin + location.pathname); } }
    else if ((B.store.get('lang') === 'hi' || /[?&]hl=hi\b/.test(location.search)) && $('#in-english')) { b.click(); }
  })();

  /* --- Share as a picture: drawn on the phone itself, only when asked for --- */
  (function () {
    var open = $('[data-picture]'), box = $('#picture'); if (!open || !box) { return; }
    var canvas = $('canvas', box), send = $('[data-send]', box), keep = $('[data-keep]', box), file = null;
    open.addEventListener('click', function () {
      var fact = $$('.answer mark', story).filter(function (m) { return !m.closest('[hidden]'); })[0];
      if (!fact) { B.say('The summary is not ready yet. Try again in a few seconds.'); return; }
      open.setAttribute('aria-busy', 'true');
      var ready = B.picture ? Promise.resolve() : new Promise(function (ok, no) { var s = document.createElement('script'); s.src = open.dataset.script; s.onload = ok; s.onerror = no; document.head.appendChild(s); });
      ready.then(function () { return B.picture(canvas, { title: $('h1').textContent.trim(), fact: fact.textContent.trim(), source: story.dataset.source, photo: open.dataset.photoUrl }); })
        .then(function (blob) {
          file = new File([blob], 'BrieflyAI story.jpg', { type: 'image/jpeg' });
          send.hidden = !(navigator.canShare && navigator.canShare({ files: [file] }));
          keep.className = 'btn ' + (send.hidden ? 'btn-solid' : 'btn-soft'); box.showModal();
        }).catch(function () { B.say('The picture could not be made. Check your connection and try again.'); })
        .finally(function () { open.removeAttribute('aria-busy'); });
    });
    send.addEventListener('click', function () { B.track('share', { method: 'picture', content_type: 'article', item_id: id }); navigator.share({ files: [file] }).then(function () { box.close(); }).catch(function () { /* closed */ }); });
    keep.addEventListener('click', function () {
      var a = document.createElement('a'); a.href = URL.createObjectURL(file); a.download = file.name; a.click();
      setTimeout(function () { URL.revokeObjectURL(a.href); }, 10000); B.say('Picture saved.', 3);
    });
  })();

  /* --- Text size, share, print, reading progress --- */
  (function () {
    var b = $('[data-size-toggle]'), sizes = ['normal', 'large', 'larger'], now = B.store.get('textSize');
    if (now === 'xlarge') { now = 'larger'; }
    function set(s) { story.dataset.size = s; b.setAttribute('aria-label', 'Text size: ' + s + '. Change'); B.store.set('textSize', s); }
    set(sizes.indexOf(now) > -1 ? now : 'normal');
    b.addEventListener('click', function () { set(sizes[(sizes.indexOf(story.dataset.size) + 1) % 3]); });
  })();
  (function () {
    var b = $('[data-share]'), copy = $('[data-copy]');
    if (b && navigator.share && matchMedia('(pointer: coarse)').matches) { /* phones: the system share sheet */
      b.removeAttribute('popovertarget');
      b.addEventListener('click', function () { B.track('share', { method: 'system', content_type: 'article', item_id: id }); navigator.share({ title: $('h1', story).textContent.trim(), url: location.href }).catch(function () { /* closed */ }); });
    }
    if (copy) {
      copy.addEventListener('click', function () {
        navigator.clipboard.writeText(location.href).then(function () { B.say('Link copied.', 3); }, function () { B.say('Copy the address from the top of your browser instead.'); });
        $('#share').hidePopover();
      });
    }
  })();
  (function () {
    var bar = $('.progress span'), text = $('.full-text');
    if (!bar || !text) { return; }
    var due = false;
    function draw() { due = false; var r = text.getBoundingClientRect(); bar.style.scale = Math.min(1, Math.max(0, (innerHeight - r.top) / r.height)) + ' 1'; }
    addEventListener('scroll', function () { if (!due) { due = true; requestAnimationFrame(draw); } }, { passive: true }); draw();
  })();

  /* --- Community posts: report, or delete as admin --- */
  $$('[data-report]').forEach(function (b) {
    b.addEventListener('click', function () {
      B.ask('Report this post?', 'We will review it against the community rules.', 'Report').then(function (yes) {
        if (yes) { B.post('/report_article/' + id).then(function (d) { B.say(d.message); b.disabled = true; }).catch(function (e) { B.say(e.message); }); }
      });
    });
  });
  $$('[data-remove]').forEach(function (b) {
    b.addEventListener('click', function () {
      B.ask('Delete this post?', 'It disappears for everyone, with its comments. This cannot be undone.', 'Delete post').then(function (yes) {
        if (yes) { B.post('/delete_community_article/' + id).then(function (d) { location.href = d.redirect_url; }).catch(function (e) { B.say(e.message); }); }
      });
    });
  });

  /* --- Discussion --- */
  var talk = $('#comments'), list = $('#comment-list');
  if (!talk) { return; }
  function total(by) { var n = $('#comment-count'); n.textContent = Math.max(0, parseInt(n.textContent, 10) + by); }
  function hideReacts() { $$('.reacts.show').forEach(function (r) { r.classList.remove('show'); }); $$('[data-react][aria-expanded="true"]').forEach(function (b) { b.setAttribute('aria-expanded', 'false'); }); }
  function tally(cid, reactions, mine) {
    var box = $('#tally-' + cid); box.textContent = '';
    Object.keys(reactions || {}).forEach(function (emoji) {
      if (reactions[emoji] > 0) { var s = document.createElement('span'); s.textContent = emoji + ' ' + reactions[emoji]; if (emoji === mine) { s.className = 'mine'; } box.appendChild(s); }
    });
    $$('#reacts-' + cid + ' button').forEach(function (b) { b.setAttribute('aria-checked', String(b.dataset.emoji === mine)); });
  }
  var sort = $('#comment-sort');
  if (sort) {
    sort.addEventListener('change', function () {
      function n(el) { return parseInt(el.id.replace('comment-', ''), 10); }
      function votes(el) { return $$(':scope > .comment-box .tally span', el).reduce(function (sum, s) { return sum + (parseInt(s.textContent.replace(/\D+/g, ''), 10) || 0); }, 0); }
      $$(':scope > .comment', list).sort(function (a, b) {
        return sort.value === 'new' ? n(b) - n(a) : sort.value === 'top' ? votes(b) - votes(a) || n(a) - n(b) : n(a) - n(b);
      }).forEach(function (el) { list.appendChild(el); });
    });
  }
  talk.addEventListener('click', function (e) {
    var b = e.target.closest('button');
    if (!e.target.closest('.reacts')) { var keep = b && b.dataset.react && $('#reacts-' + b.dataset.react).classList.contains('show'); hideReacts(); if (keep) { return; } }
    if (!b) { return; }
    var d = b.dataset, box = b.closest('.comment');
    if (d.react) { $('#reacts-' + d.react).classList.add('show'); b.setAttribute('aria-expanded', 'true'); }
    else if (d.emoji) {
      hideReacts();
      B.post('/vote_comment/' + d.comment, { emoji: d.emoji }).then(function (r) { tally(d.comment, r.reactions, r.user_reaction); }).catch(function (err) { B.say(err.message); });
    } else if (d.reply) { var form = $('#reply-' + d.reply); form.classList.toggle('show'); if (form.classList.contains('show')) { $('textarea', form).focus(); } }
    else if (d.edit) { $('#edit-' + d.edit).classList.add('show'); $('#text-' + d.edit).hidden = true; $('#edit-' + d.edit + ' textarea').focus(); }
    else if (d.cancel !== undefined) { var f = b.closest('.inline-form'), t = $('#text-' + f.id.replace('edit-', '')); f.classList.remove('show'); if (t) { t.hidden = false; } }
    else if (d.erase) {
      B.ask('Delete this comment?', 'Replies to it are deleted too. This cannot be undone.', 'Delete').then(function (yes) {
        if (!yes) { return; }
        B.post('/delete_comment/' + d.erase).then(function () { total(-1 - $$('.comment', box).length); box.remove(); }).catch(function (err) { B.say(err.message); });
      });
    }
  });
  talk.addEventListener('keydown', function (e) { if (e.key === 'Escape') { hideReacts(); } });
  talk.addEventListener('submit', function (e) {
    e.preventDefault();
    var form = e.target, area = $('textarea', form), text = area.value.trim(), b = $('[type="submit"]', form), editing = form.id.indexOf('edit-') === 0 && form.id.slice(5);
    if (!text) { area.focus(); return; }
    b.setAttribute('aria-busy', 'true');
    (editing ? B.post('/edit_comment/' + editing, { content: text }) : B.post('/add_comment/' + id, { content: text, parent_id: form.dataset.parent || null })).then(function (d) {
      if (editing) { var p = $('#text-' + editing); p.textContent = d.new_content; p.hidden = false; form.classList.remove('show'); return; }
      var none = $('#no-comments'); if (none) { none.remove(); }
      (d.parent_id ? $('#replies-' + d.parent_id) : list).insertAdjacentHTML('beforeend', d.html); /* rendered and escaped by our own server */
      if (d.parent_id) { form.classList.remove('show'); }
      total(1); form.reset();
    }).catch(function (err) { B.say(err.message); }).finally(function () { b.removeAttribute('aria-busy'); });
  });
})();
