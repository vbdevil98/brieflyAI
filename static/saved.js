/* Saved stories: the list this browser keeps, drawn as the same cards as everywhere else. */
(function () {
  'use strict';
  var B = window.BrieflyAI, $ = B.$, list = $('#saved-list'), none = $('#saved-none'), count = $('#saved-count'), clear = $('#saved-clear');
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) { e.className = cls; } if (text) { e.textContent = text; } return e; }
  function card(s) {
    var row = el('article', 'row' + (s.image ? '' : ' plain')), main = el('div', 'row-main'), h = el('h2'), a = el('a', '', s.title), by = el('div', 'by row-side'), b = el('button', 'save');
    a.href = s.url; h.appendChild(a); main.appendChild(h);
    if (s.image) { var box = el('div', 'row-photo'), img = el('img'); box.setAttribute('data-photo', ''); img.alt = ''; img.width = 400; img.height = 300; img.loading = 'lazy'; img.src = s.image; box.appendChild(img); row.appendChild(box); }
    by.appendChild(el('span', '', s.source)); if (s.at) { by.appendChild(el('time', '', new Date(s.at).toLocaleDateString('en-IN', { day: 'numeric', month: 'short' }))); }
    b.type = 'button'; b.setAttribute('aria-label', 'Remove ' + s.title.slice(0, 60)); b.setAttribute('aria-pressed', 'true');
    var on = el('span', 'on'); on.appendChild(B.icon('bookmark-simple-fill')); b.appendChild(on);
    b.addEventListener('click', function () { B.kept.drop(s.id); draw(); B.say('Removed from this device.', 3); });
    by.appendChild(b); main.appendChild(by); row.appendChild(main); return row;
  }
  function draw() {
    var all = B.kept.all();
    list.textContent = ''; all.forEach(function (s) { list.appendChild(card(s)); });
    none.hidden = all.length > 0; clear.hidden = all.length < 2;
    count.textContent = all.length ? all.length + (all.length === 1 ? ' story' : ' stories') + ', kept on this device only. They also open without internet.' : 'Kept on this device only.';
  }
  clear.addEventListener('click', function () {
    B.ask('Clear all saved stories?', 'They disappear from this device. The stories themselves stay on BrieflyAI.', 'Clear the list').then(function (yes) { if (yes) { B.kept.clear(); draw(); } });
  });
  draw();
})();
