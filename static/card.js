/* Draws one story as a tall picture (1080 x 1920), the size of a WhatsApp status or an Instagram story.
   Our own photo of the Ganges, never the newsroom's: that one is not ours to pass on. */
(function () {
  'use strict';
  var B = window.BrieflyAI, W = 1080, H = 1920, M = 88, INK = '#16140f';
  function image(src) { return new Promise(function (ok, no) { var i = new Image(); i.onload = function () { ok(i); }; i.onerror = no; i.src = src; }); }
  function lines(c, text, width) {
    var out = [], line = '';
    text.split(/\s+/).forEach(function (word) {
      var next = line ? line + ' ' + word : word;
      if (line && c.measureText(next).width > width) { out.push(line); line = word; } else { line = next; }
    });
    return out.concat(line);
  }
  /* the largest size at which the text still fits in the given number of lines */
  function fit(c, text, font, sizes, width, most) {
    for (var i = 0; i < sizes.length; i++) {
      c.font = font.replace('$', sizes[i]); var l = lines(c, text, width);
      if (l.length <= most || i === sizes.length - 1) {
        if (l.length > most) { l = l.slice(0, most); l[most - 1] = l[most - 1].replace(/[\s,.;:]*\S*$/, '') + '\u2026'; }
        return { lines: l, size: sizes[i] };
      }
    }
  }
  B.picture = function (canvas, story) {
    return Promise.all([image(story.photo), document.fonts.load('400 100px "Instrument Serif"'), document.fonts.load('700 40px Manrope'), document.fonts.load('500 40px Manrope')]).then(function (got) {
      var c = canvas.getContext('2d'), photo = got[0], k = Math.max(W / photo.width, H / photo.height), serif = '400 $px "Instrument Serif", Manrope, serif', sans = '500 $px Manrope, sans-serif';
      c.drawImage(photo, (W - photo.width * k) / 2, H - photo.height * k, photo.width * k, photo.height * k);
      c.textBaseline = 'alphabetic'; c.fillStyle = INK; c.letterSpacing = '0px';
      /* the mark */
      c.beginPath(); c.roundRect(M, 104, 84, 84, 25); c.fill();
      c.fillStyle = '#fbf8f1'; c.beginPath(); c.roundRect(M + 19, 104 + 21, 45, 9, 4.5); c.roundRect(M + 19, 104 + 38, 31, 9, 4.5); c.fill();
      c.fillStyle = '#6cc9bd'; c.beginPath(); c.roundRect(M + 19, 104 + 55, 17, 9, 4.5); c.fill();
      c.fillStyle = INK; c.font = '700 48px Manrope, sans-serif'; c.fillText('BrieflyAI', M + 108, 163);
      /* the headline, in the sky */
      var h = fit(c, story.title, serif, [124, 112, 100, 90, 80], W - 2 * M, 6), y = 300;
      c.font = serif.replace('$', h.size); h.lines.forEach(function (l) { y += h.size * (y === 300 ? .82 : 1.02); c.fillText(l, M - 4, y); });
      /* the main fact, on a pane of paper */
      var f = fit(c, story.fact, sans, [44, 40, 36], W - 2 * M - 96, 8), step = f.size * 1.42, top = y + 72, tall = 48 + 44 + 28 + f.lines.length * step + 36;
      c.save(); c.shadowColor = 'rgba(40, 28, 8, .28)'; c.shadowBlur = 64; c.shadowOffsetY = 28; c.fillStyle = 'rgba(255, 253, 247, .95)'; c.beginPath(); c.roundRect(M, top, W - 2 * M, tall, 48); c.fill(); c.restore();
      c.fillStyle = '#0b665c'; c.font = '700 32px Manrope, sans-serif'; c.fillText('AI summary', M + 48, top + 48 + 32);
      c.fillStyle = '#696252'; c.textAlign = 'right'; c.font = '500 32px Manrope, sans-serif'; c.fillText('from ' + story.source, W - M - 48, top + 48 + 32); c.textAlign = 'left';
      c.fillStyle = INK; c.font = sans.replace('$', f.size); y = top + 48 + 44 + 28; f.lines.forEach(function (l, n) { c.fillText(l, M + 48, y + f.size + n * step - 4); });
      /* where to read it */
      c.font = '700 40px Manrope, sans-serif'; var w = c.measureText('brieflyai.in').width + 80;
      c.fillStyle = INK; c.beginPath(); c.roundRect(M, H - 104 - 88, w, 88, 28); c.fill(); c.fillStyle = '#fbf8f1'; c.fillText('brieflyai.in', M + 40, H - 104 - 30);
      return new Promise(function (ok) { canvas.toBlob(ok, 'image/jpeg', .92); });
    });
  };
})();
