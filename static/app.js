/* BrieflyAI: what every page shares. No libraries; dialogs, popovers and swiping are the browser's own. */
(function () {
  'use strict';
  var doc = document, root = doc.documentElement;
  var B = window.BrieflyAI = {};
  function $(s, el) { return (el || doc).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || doc).querySelectorAll(s)); }
  B.$ = $; B.$$ = $$;
  B.store = {
    get: function (k) { try { return localStorage.getItem('brieflyai:' + k); } catch (e) { return null; } },
    set: function (k, v) { try { localStorage.setItem('brieflyai:' + k, v); } catch (e) { /* storage is off */ } },
    drop: function (k) { try { localStorage.removeItem('brieflyai:' + k); } catch (e) { /* storage is off */ } }
  };
  B.icon = function (name, small) {
    var svg = doc.createElementNS('http://www.w3.org/2000/svg', 'svg'), use = doc.createElementNS('http://www.w3.org/2000/svg', 'use');
    svg.setAttribute('class', 'i' + (small ? ' i-s' : '')); svg.setAttribute('aria-hidden', 'true');
    use.setAttribute('href', doc.body.dataset.icons + '#' + name); svg.appendChild(use);
    return svg;
  };

  /* --- Talking to the server --- */
  B.post = function (url, body) {
    var token = $('meta[name="csrf-token"]');
    return fetch(url, {
      method: 'POST', credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json', 'X-CSRFToken': token ? token.content : '' },
      body: JSON.stringify(body || {})
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (data) {
        if (r.status === 401) { throw new Error('You have been signed out. Sign in again to continue.'); }
        if (!r.ok || data.success === false) { throw new Error(data.error || 'That did not work. Please try again.'); }
        return data;
      });
    }, function () { throw new Error('No connection. Check your internet and try again.'); });
  };

  /* --- Messages --- */
  function closeNote(note) { if (note && note.parentNode) { note.remove(); } }
  B.say = function (text, seconds) {
    var notes = $('#notes'), note = doc.createElement('div'), span = doc.createElement('span'), x = doc.createElement('button');
    note.className = 'note'; span.textContent = text; x.type = 'button'; x.setAttribute('aria-label', 'Close message'); x.appendChild(B.icon('x', true));
    note.appendChild(span); note.appendChild(x); notes.appendChild(note);
    x.addEventListener('click', function () { closeNote(note); });
    setTimeout(function () { closeNote(note); }, (seconds || 5) * 1000);
    return note;
  };
  $$('.note').forEach(function (note) {
    $('button', note).addEventListener('click', function () { closeNote(note); });
    setTimeout(function () { closeNote(note); }, 8000);
  });

  /* --- Dialogs --- */
  B.ask = function (title, text, yes) {
    var box = $('#ask');
    $('h2', box).textContent = title; $('p', box).textContent = text; $('[value="yes"]', box).textContent = yes;
    box.returnValue = ''; box.showModal();
    return new Promise(function (done) {
      box.addEventListener('close', function () { done(box.returnValue === 'yes'); }, { once: true });
    });
  };
  doc.addEventListener('click', function (e) {
    var opener = e.target.closest('[data-open]'), closer = e.target.closest('[data-close]');
    if (opener) { var box = doc.getElementById(opener.dataset.open); if (box) { e.preventDefault(); box.showModal(); } }
    if (closer) { closer.closest('dialog').close(); }
    if (e.target.tagName === 'DIALOG' && e.target.open) { /* a click on the dark area around it */
      var r = e.target.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) { e.target.close(); }
    }
  });
  $$('[popover]').forEach(function (pop) {
    pop.addEventListener('beforetoggle', function (e) {
      if (e.newState !== 'open') { return; }
      var by = $('[popovertarget="' + pop.id + '"]').getBoundingClientRect(), up = by.bottom > innerHeight * 0.65;
      pop.style.position = 'fixed';
      pop.style.top = up ? 'auto' : by.bottom + 8 + 'px'; pop.style.bottom = up ? innerHeight - by.top + 8 + 'px' : 'auto';
      if (by.left > innerWidth / 2) { pop.style.left = 'auto'; pop.style.right = innerWidth - by.right + 'px'; }
      else { pop.style.right = 'auto'; pop.style.left = by.left + 'px'; }
    });
  });

  /* --- Light and dark. The page follows the device until someone chooses. --- */
  function showTheme() {
    var dark = root.dataset.theme === 'dark';
    $$('[data-theme-toggle]').forEach(function (b) {
      b.setAttribute('aria-pressed', String(dark)); b.setAttribute('aria-label', dark ? 'Use the light theme' : 'Use the dark theme');
      var use = $('use', b); if (use) { use.setAttribute('href', doc.body.dataset.icons + '#' + (dark ? 'sun' : 'moon')); }
      var words = $('span', b); if (words) { words.textContent = dark ? 'Light theme' : 'Dark theme'; }
    });
    $$('meta[name="theme-color"]').forEach(function (m) { m.removeAttribute('media'); m.content = dark ? '#181818' : '#ffffff'; });
  }
  $$('[data-theme-toggle]').forEach(function (b) {
    b.addEventListener('click', function () {
      var dark = root.dataset.theme !== 'dark';
      root.dataset.theme = dark ? 'dark' : 'light';
      doc.cookie = 'darkMode=' + (dark ? 'enabled' : 'disabled') + ';path=/;max-age=31536000;SameSite=Lax';
      showTheme();
    });
  });
  showTheme();

  /* --- Search --- */
  var top = $('.top'), find = $('.find input');
  function openSearch() {
    if (!find) { return; }
    top.classList.add('is-searching'); find.focus(); find.select();
    $$('[data-search]').forEach(function (b) { b.setAttribute('aria-expanded', 'true'); });
  }
  $$('[data-search]').forEach(function (b) {
    b.addEventListener('click', function () {
      if (top.classList.contains('is-searching')) { top.classList.remove('is-searching'); b.setAttribute('aria-expanded', 'false'); } else { openSearch(); }
    });
  });
  if (location.hash === '#search') { openSearch(); }
  var clear = $('.find .clear');
  if (clear) { clear.addEventListener('click', function () { find.value = ''; find.focus(); }); }

  /* --- Photos that fail to load leave no hole --- */
  function noPhoto(img) {
    if (img.dataset.full && img.src !== img.dataset.full) { img.src = img.dataset.full; return; } /* no small copy: use the original */
    var row = img.closest('.row'), slide = img.closest('.slide');
    if (row) { row.classList.add('plain'); } if (slide) { slide.classList.add('no-photo'); }
    (img.closest('[data-photo]') || img).remove();
  }
  doc.addEventListener('error', function (e) { if (e.target.tagName === 'IMG') { noPhoto(e.target); } }, true);
  $$('img').forEach(function (img) { if (img.complete && img.naturalWidth === 0 && img.getAttribute('src')) { noPhoto(img); } });

  /* --- "12 min ago" keeps counting --- */
  setInterval(function () {
    $$('time[data-ago]').forEach(function (t) {
      var m = Math.floor((Date.now() - Date.parse(t.dateTime)) / 60000);
      if (m >= 1 && m < 60) { t.textContent = m + ' min ago'; }
    });
  }, 60000);

  /* --- Saving stories --- */
  B.save = function (b) {
    var d = b.dataset;
    b.setAttribute('aria-busy', 'true');
    B.post('/toggle_bookmark/' + encodeURIComponent(d.save), {
      is_community_article: d.community || 'false', title: d.title, source_name: d.source, image_url: d.image, description: d.description, published_at: d.published
    }).then(function (data) {
      var on = data.status === 'added', words = $('span:not(.sr)', b);
      b.setAttribute('aria-pressed', String(on));
      if (words) { words.textContent = on ? 'Saved' : 'Save'; }
      B.say(data.message, 3);
    }).catch(function (err) { B.say(err.message); }).finally(function () { b.removeAttribute('aria-busy'); });
  };
  doc.addEventListener('click', function (e) { var b = e.target.closest('[data-save]'); if (b) { e.preventDefault(); B.save(b); } });

  /* --- Stories you opened on this device. Never leaves the browser. --- */
  B.recent = {
    all: function () { try { var l = JSON.parse(B.store.get('recent') || '[]'); return Array.isArray(l) ? l : []; } catch (e) { return []; } },
    add: function (item) {
      var list = B.recent.all().filter(function (x) { return x.url !== item.url; });
      list.unshift(item); B.store.set('recent', JSON.stringify(list.slice(0, 8)));
    }
  };
  (function () {
    var box = $('#recent'), list = box && $('ul', box), items = box ? B.recent.all().slice(0, 4) : [];
    if (!items.length) { return; }
    items.forEach(function (item) {
      var li = doc.createElement('li'), a = doc.createElement('a'), s = doc.createElement('span');
      a.className = 't'; a.href = item.url; a.textContent = item.title; s.textContent = item.source || '';
      li.appendChild(a); li.appendChild(s); list.appendChild(li);
    });
    box.hidden = false;
    $('button', box).addEventListener('click', function () { B.store.drop('recent'); box.hidden = true; B.say('List cleared.', 3); });
  })();

  /* --- New stories arrived while the page was open --- */
  (function () {
    var pill = $('#fresh');
    if (!pill || !pill.dataset.since) { return; }
    setInterval(function () {
      if (doc.hidden) { return; }
      fetch('/api/latest-stamp?since=' + encodeURIComponent(pill.dataset.since)).then(function (r) { return r.json(); }).then(function (d) {
        if (d.new_count) { $('span', pill).textContent = d.new_count === 1 ? '1 new story' : d.new_count + ' new stories'; pill.hidden = false; }
      }).catch(function () { /* a nicety; stay quiet */ });
    }, 120000);
    pill.addEventListener('click', function () { scrollTo(0, 0); location.reload(); });
  })();

  /* --- Forms --- */
  $$('form[data-check]').forEach(function (form) {
    form.noValidate = true;
    form.addEventListener('submit', function (e) {
      form.classList.add('tried');
      if (!form.checkValidity()) { e.preventDefault(); $(':invalid', form).focus(); return; }
      var b = $('[type="submit"]', form);
      if (b) { b.setAttribute('aria-busy', 'true'); if (b.dataset.busy) { b.textContent = b.dataset.busy; } }
    });
  });
  addEventListener('pageshow', function () { $$('[type="submit"][aria-busy]').forEach(function (b) { b.removeAttribute('aria-busy'); }); });
  $$('.pass button').forEach(function (b) {
    b.addEventListener('click', function () {
      var input = $('input', b.parentNode), show = input.type === 'password';
      input.type = show ? 'text' : 'password'; b.textContent = show ? 'Hide' : 'Show'; b.setAttribute('aria-pressed', String(show)); input.focus();
    });
  });
  $$('[data-count]').forEach(function (out) {
    var box = doc.getElementById(out.dataset.count), update = function () { out.textContent = box.value.length + ' of ' + box.maxLength; };
    box.addEventListener('input', update); update();
  });
  /* A half written post survives a refresh or a wrong click. */
  (function () {
    var form = $('#post-form');
    if (!form) { return; }
    var note = $('.draft', form), fields = $$('[name]', form).filter(function (f) { return f.type !== 'hidden'; });
    try {
      var saved = JSON.parse(B.store.get('draft') || 'null');
      if (saved) { fields.forEach(function (f) { if (saved[f.name]) { f.value = saved[f.name]; } }); note.hidden = false; }
    } catch (e) { /* unreadable draft */ }
    form.addEventListener('input', function () {
      var draft = {}, any = false;
      fields.forEach(function (f) { if (f.value.trim() && f.value !== f.defaultValue) { draft[f.name] = f.value; any = true; } });
      if (any) { B.store.set('draft', JSON.stringify(draft)); } else { B.store.drop('draft'); }
      note.hidden = !any;
    });
    form.addEventListener('submit', function () { if (form.checkValidity()) { B.store.drop('draft'); } });
    $('button', note).addEventListener('click', function () { B.store.drop('draft'); form.reset(); note.hidden = true; });
  })();

  /* --- Keyboard --- */
  (function () {
    var g = 0;
    doc.addEventListener('keydown', function (e) {
      var el = doc.activeElement;
      if (e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) || el.isContentEditable || $('dialog[open]')) { return; }
      var k = e.key, act = {
        '/': function () { if (find) { openSearch(); } else { location.href = '/news#search'; } },
        '?': function () { $('#keys').showModal(); },
        m: function () { $('#menu').showModal(); },
        d: function () { $('[data-theme-toggle]').click(); },
        t: function () { scrollTo({ top: 0, behavior: 'smooth' }); },
        b: function () { var s = $('.story [data-save]'); if (s) { s.click(); } },
        c: function () { var c = $('#comments'); if (c) { c.scrollIntoView({ behavior: 'smooth' }); } },
        g: function () { g = Date.now(); }
      };
      if (g && Date.now() - g < 1200 && (k === 'h' || k === 'p' || k === 'b')) {
        g = 0; e.preventDefault(); location.href = { h: '/news', p: '/profile', b: '/brief' }[k]; return;
      }
      if (k === 'j' || k === 'k') {
        var links = $$('.lead h2 a, .row h3 a'), i = links.indexOf(el), next = links[k === 'j' ? i + 1 : Math.max(0, i - 1)];
        if (next) { e.preventDefault(); next.focus(); next.scrollIntoView({ block: 'center' }); }
        return;
      }
      if (act[k]) { e.preventDefault(); act[k](); }
    });
  })();

  /* --- The photo you tapped grows into the story (browsers that support it) --- */
  addEventListener('pageswap', function (e) {
    if (!e.viewTransition || !e.activation || !e.activation.entry.url) { return; }
    var path = new URL(e.activation.entry.url).pathname;
    var link = $$('.row h3 a, .lead h2 a').filter(function (a) { return a.pathname === path; })[0];
    var img = link && $('img', link.closest('article'));
    if (img) { img.style.viewTransitionName = 'story-photo'; e.viewTransition.finished.finally(function () { img.style.viewTransitionName = ''; }); }
  });

  /* --- Sentence that lights up as it is read (front page) --- */
  (function () {
    var say = $('.say');
    if (!say) { return; }
    var parts = $$('span', say);
    if (!('IntersectionObserver' in window) || matchMedia('(prefers-reduced-motion: reduce)').matches) { parts.forEach(function (p) { p.classList.add('on'); }); return; }
    var waiting = 0, seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) { return; }
        seen.unobserve(en.target); setTimeout(function () { en.target.classList.add('on'); waiting--; }, 60 * waiting++);
      });
    }, { rootMargin: '9999px 0px -30% 0px' }); /* anything already above the line counts, however fast it was scrolled */
    parts.forEach(function (p) { seen.observe(p); });
  })();

  /* --- Once the page is idle: visitor counts and offline support --- */
  addEventListener('load', function () {
    var idle = window.requestIdleCallback || function (f) { setTimeout(f, 1500); };
    idle(function () {
      var ga = doc.body.dataset.ga;
      if (ga) {
        window.dataLayer = window.dataLayer || []; window.gtag = function () { window.dataLayer.push(arguments); };
        window.gtag('js', new Date()); window.gtag('config', ga);
        var s = doc.createElement('script'); s.async = true; s.src = 'https://www.googletagmanager.com/gtag/js?id=' + ga; doc.head.appendChild(s);
      }
      if ('serviceWorker' in navigator) { navigator.serviceWorker.register('/sw.js').catch(function () { /* works without it */ }); }
    }, { timeout: 4000 });
  });
})();
