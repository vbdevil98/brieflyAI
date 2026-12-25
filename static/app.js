/* BrieflyAI: what every page shares. No libraries; dialogs, popovers and swiping are the browser's own. */
(function () {
  'use strict';
  var doc = document, root = doc.documentElement;
  var B = window.BrieflyAI = {};
  function $(s, el) { return (el || doc).querySelector(s); }
  function $$(s, el) { return Array.prototype.slice.call((el || doc).querySelectorAll(s)); }
  B.$ = $; B.$$ = $$;
  var calm = B.calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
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

  /* --- A sign of life: the first touch, key or movement of the mouse. Programs that open pages and
     leave give none, so nothing is counted, written by the AI or paid for because of them. --- */
  var SIGNS = ['pointerdown', 'pointermove', 'touchstart', 'wheel', 'keydown'], living = false, waiting = [], spot = null;
  try { living = sessionStorage.getItem('brieflyai:alive') === '1'; } catch (e) { /* storage is off */ }
  function wake(e) {
    if (living || !e.isTrusted) { return; }
    if (e.type === 'pointermove') { /* the browser sends one by itself when a page settles, even without a mouse: only a change of place counts */
      var now = e.screenX + ',' + e.screenY, moved = spot !== null && spot !== now;
      spot = now; if (!moved) { return; }
    }
    living = true;
    try { sessionStorage.setItem('brieflyai:alive', '1'); } catch (x) { /* storage is off */ }
    SIGNS.forEach(function (n) { removeEventListener(n, wake, true); });
    waiting.splice(0).forEach(function (f) { f(); });
  }
  if (!living) { SIGNS.forEach(function (n) { addEventListener(n, wake, { capture: true, passive: true }); }); }
  B.isAlive = function () { return living; };
  B.alive = function (f) { if (living) { f(); } else { waiting.push(f); } };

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

  /* --- What readers use, for the visitor counts (nothing about who they are) --- */
  var untold = [];
  B.track = function (name, details) { if (window.gtag) { window.gtag('event', name, details || {}); } else if (doc.body.dataset.ga) { untold.push([name, details || {}]); } };
  doc.addEventListener('click', function (e) { var t = e.target.closest && e.target.closest('[data-track]'); if (t) { B.track(t.dataset.track, { method: t.dataset.method, content_type: location.pathname.split('/')[1] || 'front' }); } });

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
    $$('meta[name="theme-color"]').forEach(function (m) { m.removeAttribute('media'); m.content = dark ? '#131209' : '#f6f2ea'; });
  }
  $$('[data-theme-toggle]').forEach(function (b) {
    b.addEventListener('click', function () {
      function change() {
        var dark = root.dataset.theme !== 'dark';
        root.dataset.theme = dark ? 'dark' : 'light';
        doc.cookie = 'darkMode=' + (dark ? 'enabled' : 'disabled') + ';path=/;max-age=31536000;SameSite=Lax';
        showTheme();
      }
      if (!doc.startViewTransition || calm || $('dialog[open]')) { change(); return; }
      /* the new theme opens like an iris from the button */
      var r = b.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2, far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
      root.classList.add('theme-turn');
      var turn = doc.startViewTransition(change);
      turn.ready.then(function () {
        root.animate({ clipPath: ['circle(0 at ' + x + 'px ' + y + 'px)', 'circle(' + far + 'px at ' + x + 'px ' + y + 'px)'] },
          { duration: 600, easing: 'cubic-bezier(.22, 1, .36, 1)', pseudoElement: '::view-transition-new(root)' });
      }).catch(function () { /* the theme changed anyway */ });
      turn.finished.finally(function () { root.classList.remove('theme-turn'); });
    });
  });
  showTheme();

  /* --- Search --- */
  var top = $('.top'), find = $('.top .find input');
  function openSearch() {
    if (!find) { return; }
    top.classList.add('is-searching'); find.focus(); find.select();
    $$('[data-search]').forEach(function (b) { b.setAttribute('aria-expanded', 'true'); });
  }
  $$('[data-search]').forEach(function (b) {
    b.addEventListener('click', function (e) {
      if (!find) { return; } /* no search box on this page: the link goes to the news page and opens it there */
      e.preventDefault();
      if (top.classList.contains('is-searching')) { top.classList.remove('is-searching'); b.setAttribute('aria-expanded', 'false'); } else { openSearch(); }
    });
  });
  if (location.hash === '#search') { openSearch(); }
  var clear = $('.top .find .clear');
  if (clear) { clear.addEventListener('click', function () { find.value = ''; find.focus(); }); }

  /* --- Photos that fail to load leave no hole --- */
  function noPhoto(img) {
    if (img.dataset.full && img.src !== img.dataset.full) { img.src = img.dataset.full; return; } /* no small copy: use the original */
    var ring = img.closest('.rings li'), story = img.closest('.row, .cover, .mini'), slide = img.closest('.slide');
    if (img.classList.contains('slide-blur')) { img.remove(); return; }
    if (ring) { ring.remove(); return; }
    if (story) { story.classList.add('plain'); } if (slide) { slide.classList.add('no-photo'); }
    if (img.closest('.story-photo')) { doc.body.classList.remove('over', 'story-over'); }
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

  /* --- Saving stories: in the account when signed in, otherwise on this device --- */
  var member = doc.body.dataset.user === 'yes', SHELF = 'brieflyai-saved';
  B.kept = {
    all: function () { try { var l = JSON.parse(B.store.get('saved') || '[]'); return Array.isArray(l) ? l : []; } catch (e) { return []; } },
    has: function (id) { return B.kept.all().some(function (s) { return s.id === id; }); },
    add: function (s) {
      B.store.set('saved', JSON.stringify([s].concat(B.kept.all().filter(function (o) { return o.id !== s.id; })).slice(0, 200)));
      if (window.caches) { caches.open(SHELF).then(function (c) { return c.add(s.url); }).catch(function () { /* readable online only */ }); }
      return B.kept.has(s.id);
    },
    drop: function (id) {
      B.store.set('saved', JSON.stringify(B.kept.all().filter(function (s) {
        if (s.id === id && window.caches) { caches.open(SHELF).then(function (c) { return c.delete(s.url); }).catch(function () { /* nothing kept */ }); }
        return s.id !== id;
      })));
    },
    clear: function () { B.store.drop('saved'); if (window.caches) { caches.delete(SHELF); } }
  };
  function showSaved(b, on) {
    var words = $('span:not(.sr)', b);
    b.setAttribute('aria-pressed', String(on)); if (words && b.classList.contains('save-text')) { words.textContent = on ? 'Saved' : 'Save'; }
  }
  B.save = function (b) {
    var d = b.dataset;
    if (!member) {
      var on = !B.kept.has(d.save);
      if (on) {
        if (!B.kept.add({ id: d.save, url: '/article/' + d.save, title: d.title, source: d.source, image: d.image, at: d.published })) { B.say('This browser does not allow saving, for example in a private window.'); return; }
        B.track('save_story', { item_id: d.save });
      } else { B.kept.drop(d.save); }
      $$('[data-save="' + d.save + '"]').forEach(function (same) { showSaved(same, on); });
      B.say(on ? 'Saved on this device. Find it under Saved.' : 'Removed from saved stories.', 3);
      return;
    }
    b.setAttribute('aria-busy', 'true');
    B.post('/toggle_bookmark/' + encodeURIComponent(d.save), {
      is_community_article: d.community || 'false', title: d.title, source_name: d.source, image_url: d.image, description: d.description, published_at: d.published
    }).then(function (data) {
      showSaved(b, data.status === 'added'); B.say(data.message, 3);
    }).catch(function (err) { B.say(err.message); }).finally(function () { b.removeAttribute('aria-busy'); });
  };
  doc.addEventListener('click', function (e) { var b = e.target.closest('[data-save]'); if (b) { e.preventDefault(); B.save(b); } });
  if (!member) { $$('[data-save]').forEach(function (b) { if (B.kept.has(b.dataset.save)) { showSaved(b, true); } }); }
  else if (B.kept.all().length) { /* just signed in: the list from this device joins the account */
    var moving = B.kept.all().reverse(), moved = 0;
    moving.reduce(function (before, s) {
      return before.then(function () { return B.post('/toggle_bookmark/' + encodeURIComponent(s.id), { only: 'add', title: s.title, source_name: s.source, image_url: s.image, published_at: s.at }); })
        .then(function () { moved++; B.kept.drop(s.id); }, function () { /* stays on the device */ });
    }, Promise.resolve()).then(function () { if (moved) { B.say(moved + (moved === 1 ? ' saved story' : ' saved stories') + ' from this device joined your account.'); } });
  }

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
        g: function () { g = Date.now(); }
      };
      if (g && Date.now() - g < 1200 && (k === 'h' || k === 's' || k === 'b')) {
        g = 0; e.preventDefault(); location.href = { h: '/news', s: doc.body.dataset.saved, b: '/brief' }[k]; return;
      }
      if (k === 'j' || k === 'k') {
        var links = $$('.lead h2 a, .row h2 a, .row h3 a, .mini h3 a'), i = links.indexOf(el), next = links[k === 'j' ? i + 1 : Math.max(0, i - 1)];
        if (next) { e.preventDefault(); next.focus(); next.scrollIntoView({ block: 'center' }); }
        return;
      }
      if (act[k]) { e.preventDefault(); act[k](); }
    });
  })();

  /* --- The photo you tapped grows into the story (browsers that support it) --- */
  ['pageswap', 'pagereveal'].forEach(function (moment) { /* a skipped animation is not an error */
    addEventListener(moment, function (e) { if (e.viewTransition) { ['ready', 'finished', 'updateCallbackDone'].forEach(function (p) { if (e.viewTransition[p]) { e.viewTransition[p].catch(function () { /* skipped */ }); } }); } });
  });
  addEventListener('pageswap', function (e) {
    if (!e.viewTransition || !e.activation || !e.activation.entry.url) { return; }
    var path = new URL(e.activation.entry.url).pathname;
    var img = null;
    $$('article a[href]').forEach(function (a) {
      if (img || a.pathname !== path) { return; }
      var pic = $('img', a.closest('article')), r = pic && pic.getBoundingClientRect();
      if (r && r.bottom > 0 && r.top < innerHeight) { img = pic; }
    });
    if (img) { img.style.viewTransitionName = 'story-photo'; e.viewTransition.finished.catch(function () { /* skipped */ }).then(function () { img.style.viewTransitionName = ''; }); }
  });

  /* --- Sentence that lights up as it is read (front page) --- */
  (function () {
    var say = $('.say');
    if (!say) { return; }
    var parts = $$('span', say);
    if (!('IntersectionObserver' in window) || calm) { parts.forEach(function (p) { p.classList.add('on'); }); return; }
    var waiting = 0, seen = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) { return; }
        seen.unobserve(en.target); setTimeout(function () { en.target.classList.add('on'); waiting--; }, 60 * waiting++);
      });
    }, { rootMargin: '9999px 0px -30% 0px' }); /* anything already above the line counts, however fast it was scrolled */
    parts.forEach(function (p) { seen.observe(p); });
  })();

  /* --- The topic you are in is always in view in the row of topics --- */
  $$('.sections [aria-current]').forEach(function (a) { var row = a.closest('ul'); row.scrollLeft = a.offsetLeft - (row.clientWidth - a.offsetWidth) / 2; });

  /* --- Cards rise into place the first time they are seen, one after another --- */
  (function () {
    var cards = $$('.rise');
    function show(el, wait) {
      el.style.setProperty('--d', wait + 'ms'); el.classList.add('in');
      setTimeout(function () { el.classList.add('done'); el.style.removeProperty('--d'); }, 800 + wait);
    }
    if (!('IntersectionObserver' in window)) { cards.forEach(function (el) { show(el, 0); }); return; }
    var seen = new IntersectionObserver(function (entries) {
      var n = 0;
      entries.forEach(function (en) { if (en.isIntersecting) { seen.unobserve(en.target); show(en.target, Math.min(n++, 5) * 70); } });
    }, { rootMargin: '9999px 9999px -6% 9999px' });
    cards.forEach(function (el) { seen.observe(el); });
  })();
  root.classList.add('ready');

  /* --- A slow page shows at once that something is happening --- */
  doc.addEventListener('click', function (e) {
    var a = e.target.closest && e.target.closest('a[href]');
    if (!a || e.defaultPrevented || e.button || e.metaKey || e.ctrlKey || e.shiftKey || a.target || a.hasAttribute('download') || a.origin !== location.origin || (a.pathname === location.pathname && a.hash)) { return; }
    var t = setTimeout(function () { root.classList.add('leaving'); }, 250);
    window.addEventListener('pagehide', function () { clearTimeout(t); root.classList.remove('leaving'); }, { once: true });
    setTimeout(function () { root.classList.remove('leaving'); }, 60000);
  });
  window.addEventListener('pageshow', function () { root.classList.remove('leaving'); });

  /* --- The server was slow, so the last version was shown. The new one has just arrived. --- */
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.addEventListener('message', function (e) {
      if (!e.data || e.data.fresh !== location.pathname) { return; }
      var b = $('#fresh');
      if (!b) { b = doc.createElement('button'); b.type = 'button'; b.className = 'btn btn-solid fresh'; b.appendChild(doc.createElement('span')); doc.body.appendChild(b); }
      $('span', b).textContent = 'See the latest version'; b.hidden = false;
      b.addEventListener('click', function (ev) { ev.stopImmediatePropagation(); location.reload(); }, true);
    });
    if (navigator.serviceWorker.startMessages) { navigator.serviceWorker.startMessages(); }
  }

  /* --- On your home screen, like an app --- */
  (function () {
    var item = $('[data-install]'), ask = null;
    if (!item || matchMedia('(display-mode: standalone)').matches || navigator.standalone) { return; }
    var apple = /iPhone|iPad|iPod/.test(navigator.userAgent) || (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);
    if (apple) { item.closest('li').hidden = false; }
    window.addEventListener('beforeinstallprompt', function (e) { e.preventDefault(); ask = e; item.closest('li').hidden = false; });
    item.addEventListener('click', function () { if (ask) { ask.prompt(); ask = null; item.closest('li').hidden = true; } else { $('#install').showModal(); } });
  })();

  /* --- A reminder every day, from the phone's own calendar --- */
  (function () {
    var go = $('[data-remind]'); if (!go) { return; }
    var android = /Android/.test(navigator.userAgent);
    function link() {
      var at = $('[name="remind-at"]:checked').value, day = new Date(Date.now() + 864e5 + 198e5).toISOString().slice(0, 10).replace(/-/g, ''), end = at.slice(0, 2) + '05';
      go.href = android ? 'https://calendar.google.com/calendar/render?action=TEMPLATE&text=' + encodeURIComponent('Today’s news in 5 minutes') + '&dates=' + day + 'T' + at + '00/' + day + 'T' + end + '00&ctz=Asia/Kolkata&recur=' + encodeURIComponent('RRULE:FREQ=DAILY') + '&details=' + encodeURIComponent('Your brief is ready: ' + go.dataset.remind)
        : '/daily-reminder.ics?at=' + at;
      if (android) { go.target = '_blank'; go.rel = 'noopener'; }
    }
    $$('[name="remind-at"]').forEach(function (r) { r.addEventListener('change', link); }); link();
    go.addEventListener('click', function () { B.track('reminder_set', { at: $('[name="remind-at"]:checked').value }); setTimeout(function () { $('#remind').close(); }, 400); });
  })();

  /* --- Copy a prepared text, print, read a whole page aloud --- */
  $$('[data-print]').forEach(function (b) { b.addEventListener('click', function () { B.track('print', {}); window.print(); }); });
  $$('[data-copy-text]').forEach(function (b) {
    b.addEventListener('click', function () {
      navigator.clipboard.writeText(doc.getElementById(b.dataset.copyText).value).then(function () { B.say(b.dataset.done, 3); B.track('share', { method: 'copy', content_type: location.pathname.split('/')[1] }); },
        function () { B.say('Copying is not allowed in this browser. Use Print or WhatsApp instead.'); });
    });
  });
  (function () {
    var b = $('[data-read-all]'); if (!b || !('speechSynthesis' in window)) { return; }
    var parts = $$('[data-read]'), words = $('span', b), start = words.textContent, on = false; b.hidden = false;
    function set(v) { on = v; b.setAttribute('aria-pressed', String(v)); words.textContent = v ? b.dataset.stop : start; $('use', b).setAttribute('href', doc.body.dataset.icons + (v ? '#stop' : '#headphones')); parts.forEach(function (p) { p.classList.remove('speaking'); }); }
    function read(i) {
      if (!on) { return; } if (i >= parts.length) { set(false); return; }
      parts.forEach(function (p, n) { p.classList.toggle('speaking', n === i); }); parts[i].scrollIntoView({ block: 'center', behavior: calm ? 'auto' : 'smooth' });
      var u = new SpeechSynthesisUtterance($$('h2, p:not(.quiet), blockquote', parts[i]).map(function (x) { return x.textContent.trim(); }).join('. ')); u.lang = b.dataset.voice;
      u.onend = function () { setTimeout(function () { read(i + 1); }, 400); }; u.onerror = function () { set(false); }; speechSynthesis.speak(u);
    }
    b.addEventListener('click', function () { speechSynthesis.cancel(); if (on) { set(false); } else { set(true); B.track('listen', { content_type: location.pathname.split('/')[1] }); read(0); } });
    addEventListener('pagehide', function () { speechSynthesis.cancel(); });
  })();
  /* --- One more reader of this page: a number, nothing about who --- */
  if (doc.body.dataset.place && navigator.sendBeacon) {
    var look, countReader = function () { clearTimeout(look); if (!doc.hidden) { look = setTimeout(function () { doc.removeEventListener('visibilitychange', countReader); navigator.sendBeacon('/api/seen/page/' + doc.body.dataset.place); }, 4000); } };
    B.alive(function () { doc.addEventListener('visibilitychange', countReader); countReader(); });
  }

  /* --- Copy a code or an ID --- */
  $$('[data-copy-from]').forEach(function (b) {
    b.addEventListener('click', function () {
      navigator.clipboard.writeText(doc.getElementById(b.dataset.copyFrom).textContent.trim()).then(function () { B.say(b.dataset.done); }, function () { B.say('Copying is not allowed in this browser. Hold your finger on it to copy.'); });
    });
  });
  /* --- A school's name on top of the assembly sheet (with the pass). Stays on this device. --- */
  (function () {
    var field = $('#school-name'); if (!field) { return; }
    var head = $('.letterhead'), text = $('#school-text'), wa = $('.school-acts .btn-whatsapp'), plain = text.value;
    function show() {
      var name = field.value.trim().replace(/\s+/g, ' '); head.textContent = name; head.hidden = !name;
      text.value = name ? '*' + name + '*\n' + plain : plain; wa.href = 'https://wa.me/?text=' + encodeURIComponent(text.value); B.store.set('school', name);
    }
    field.value = B.store.get('school') || ''; field.addEventListener('input', show); show();
  })();
  /* --- Buy us a chai: the code follows the amount --- */
  (function () {
    var box = $('#chai'); if (!box) { return; }
    var img = $('[data-code]', box), id = $('#upi-id').textContent.trim();
    $$('[name="chai"]').forEach(function (r) { r.addEventListener('change', function () { img.src = img.dataset.code.replace('AMOUNT', r.value); img.alt = 'UPI code ' + (r.value === '0' ? 'for any amount' : 'for ₹' + r.value); }); });
    $('[data-copy-id]', box).addEventListener('click', function () {
      B.track('support', { method: 'copy' });
      navigator.clipboard.writeText(id).then(function () { B.say('UPI ID copied. Paste it in your UPI app.'); }, function () { B.say('Copying is not allowed in this browser. Hold your finger on the ID to copy it.'); });
    });
  })();

  /* --- An ad pinned to the bottom edge must not cover the tab bar --- */
  if (window.MutationObserver && $('script[src*="adsbygoogle"]')) {
    new MutationObserver(function () {
      var pinned = $('ins.adsbygoogle[data-anchor-status="displayed"]'), r = pinned && pinned.getBoundingClientRect();
      root.style.setProperty('--pinned', (r && r.top > innerHeight / 2 ? Math.round(innerHeight - r.top) : 0) + 'px');
    }).observe(doc.body, { subtree: true, childList: true, attributes: true, attributeFilter: ['data-anchor-status'] });
  }
  if (!$('.hero')) { B.store.set('reader', '1'); } /* somebody who reads: the front page then opens the news at once */

  /* --- "Back" goes back to where you were, not always to the news --- */
  $$('[data-back-link]').forEach(function (a) {
    a.addEventListener('click', function (e) {
      if (doc.referrer && new URL(doc.referrer).origin === location.origin && history.length > 1 && !e.metaKey && !e.ctrlKey) { e.preventDefault(); history.back(); }
    });
  });

  /* --- Once the page is idle: visitor counts and offline support --- */
  addEventListener('load', function () {
    var idle = window.requestIdleCallback || function (f) { setTimeout(f, 1500); };
    idle(function () {
      var ga = doc.body.dataset.ga;
      if (ga) {
        window.dataLayer = window.dataLayer || []; window.gtag = function () { window.dataLayer.push(arguments); };
        window.gtag('js', new Date()); window.gtag('config', ga); untold.splice(0).forEach(function (t) { window.gtag('event', t[0], t[1]); });
        var s = doc.createElement('script'); s.async = true; s.src = 'https://www.googletagmanager.com/gtag/js?id=' + ga; doc.head.appendChild(s);
      }
      if ('serviceWorker' in navigator) { navigator.serviceWorker.register('/sw.js').catch(function () { /* works without it */ }); }
    }, { timeout: 4000 });
  });
})();
