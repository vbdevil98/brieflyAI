/* The brief: ten stories side by side. Swiping is the browser's own scrolling; this adds buttons, keys and a voice. */
(function () {
  'use strict';
  var B = window.BrieflyAI, $ = B.$, $$ = B.$$, deck = $('.deck');
  if (!deck) { return; }
  var slides = $$('.slide', deck), steps = $$('.steps a'), back = $('[data-back]'), next = $('[data-next]'), where = $('#where');
  var stories = slides.length - 1, now = -1, told = false, calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  function go(i) { deck.scrollTo({ left: slides[Math.min(slides.length - 1, Math.max(0, i))].offsetLeft, behavior: calm ? 'auto' : 'smooth' }); }
  function at(i) {
    if (i === now) { return; }
    now = i;
    steps.forEach(function (a, n) { a.classList.toggle('seen', n <= i); if (n === i) { a.setAttribute('aria-current', 'step'); } else { a.removeAttribute('aria-current'); } });
    where.textContent = i < stories ? 'Story ' + (i + 1) + ' of ' + stories : 'All read';
    if (i === stories && !told) { told = true; B.track('brief_finished', { stories: stories }); }
    back.disabled = i === 0; next.hidden = i >= stories;
    var sum = $('.sum', slides[i]); if (sum) { sum.classList.add('sweep'); }
    slides.forEach(function (s, n) { s.inert = n !== i; s.classList.toggle('now', n === i); });
  }
  var due = false;
  deck.addEventListener('scroll', function () { if (!due) { due = true; requestAnimationFrame(function () { due = false; at(Math.round(deck.scrollLeft / deck.clientWidth)); }); } }, { passive: true });
  addEventListener('resize', function () { deck.scrollTo({ left: slides[now].offsetLeft }); });
  back.addEventListener('click', function () { go(now - 1); }); next.addEventListener('click', function () { go(now + 1); });
  steps.forEach(function (a, n) { a.addEventListener('click', function (e) { e.preventDefault(); go(n); }); });
  $$('[data-restart]').forEach(function (b) { b.addEventListener('click', function () { go(0); }); });
  document.addEventListener('keydown', function (e) {
    if ($('dialog[open]')) { return; }
    if (e.key === 'ArrowRight' || (e.key === ' ' && e.target === document.body)) { e.preventDefault(); go(now + 1); }
    if (e.key === 'ArrowLeft') { e.preventDefault(); go(now - 1); }
    if (e.key === 'Escape') { $('[data-back-link]').click(); }
  });
  var from = slides.map(function (s) { return '#' + s.id; }).indexOf(location.hash); /* a circle on the news page opens its own story */
  if (from > 0) { deck.scrollTo({ left: slides[from].offsetLeft, behavior: 'instant' }); }
  at(Math.max(0, from));

  /* --- Listen: reads each story and turns the page itself --- */
  var b = $('[data-listen]'), on = false;
  if (b && 'speechSynthesis' in window && stories > 0) {
    b.hidden = false;
    var set = function (v) { on = v; b.setAttribute('aria-pressed', String(v)); $('span', b).textContent = v ? 'Stop' : 'Listen'; $('use', b).setAttribute('href', document.body.dataset.icons + (v ? '#stop' : '#headphones')); };
    var read = function (i) {
      if (!on) { return; }
      if (i >= stories) { set(false); go(stories); return; }
      go(i);
      var u = new SpeechSynthesisUtterance([$('h2', slides[i]).textContent, $('.sum', slides[i]).textContent].join('. ')); u.lang = 'en-IN';
      u.onend = function () { setTimeout(function () { read(i + 1); }, 500); }; u.onerror = function () { set(false); };
      speechSynthesis.speak(u);
    };
    b.addEventListener('click', function () { speechSynthesis.cancel(); if (on) { set(false); } else { set(true); read(now >= stories ? 0 : now); } });
    addEventListener('pagehide', function () { speechSynthesis.cancel(); });
  }
})();
