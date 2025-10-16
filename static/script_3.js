document.addEventListener('DOMContentLoaded', () => {
  const canvas = document.getElementById('canvas');
  const ctx = canvas.getContext('2d');
  const resultInfo = document.getElementById('result-info');
  const modelButtons = document.querySelectorAll('.model-btn');
  const eraserBtn = document.getElementById('eraser-btn');

  let drawing = false;
  let currentStroke = [];
  let currentModel = 'hangul';

  // 정적 크기: 최초 1회 DPR 보정만 수행
  function initCanvasDPR() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const displayWidth = Math.max(1, Math.floor(rect.width));
    const displayHeight = Math.max(1, Math.floor(rect.height));
    canvas.width = Math.floor(displayWidth * dpr);
    canvas.height = Math.floor(displayHeight * dpr);
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.scale(dpr, dpr);
    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#000';
  }
  initCanvasDPR(); // 리사이즈 옵저버/오리엔테이션 핸들링 제거

  modelButtons.forEach(btn => {
    btn.addEventListener('click', async () => {
      modelButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentModel = btn.dataset.model || 'hangul';
      try { await fetch('/reset', { method: 'POST' }); } catch (_) {}
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      resultInfo.innerText = '인식 결과: ';
    });
  });

  function getPos(ev) {
    const rect = canvas.getBoundingClientRect();
    let cx, cy;
    if ('clientX' in ev) { cx = ev.clientX; cy = ev.clientY; }
    else if (ev.touches && ev.touches[0]) { cx = ev.touches[0].clientX; cy = ev.touches[0].clientY; }
    else { return { x: 0, y: 0, time: Date.now() }; }
    return { x: cx - rect.left, y: cy - rect.top, time: Date.now() };
  }

  function startDrawing(ev) {
    if (ev.cancelable) ev.preventDefault();
    if (ev.pointerId != null && canvas.setPointerCapture) {
      canvas.setPointerCapture(ev.pointerId);
    }
    drawing = true;
    currentStroke = [];
    const p = getPos(ev);
    currentStroke.push({ ...p, type: 'down' });
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
  }

  function moveDrawing(ev) {
    if (!drawing) return;
    if (ev.cancelable) ev.preventDefault();
    const p = getPos(ev);
    currentStroke.push({ ...p, type: 'move' });
    ctx.lineTo(p.x, p.y);
    ctx.stroke();
  }

  function stopDrawing(ev) {
    if (!drawing) return;
    drawing = false;
    if (ev?.pointerId != null && canvas.releasePointerCapture) {
      canvas.releasePointerCapture(ev.pointerId);
    }
    ctx.beginPath();

    fetch(`/stroke?model=${encodeURIComponent(currentModel)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stroke: currentStroke }),
    })
      .then(res => res.json())
      .then(data => {
        if (data && data.success) {
          resultInfo.innerText = '인식 결과: ' + (data.text ?? '');
        } else {
          resultInfo.innerText = '인식 결과: ';
        }
      })
      .catch(() => {});
  }

  eraserBtn.addEventListener('click', async () => {
    try { await fetch('/reset', { method: 'POST' }); } catch (_) {}
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    resultInfo.innerText = '인식 결과: ';
  });

  canvas.addEventListener('pointerdown', startDrawing, { passive: false });
  canvas.addEventListener('pointermove', moveDrawing, { passive: false });
  canvas.addEventListener('pointerup', stopDrawing);
  canvas.addEventListener('pointercancel', stopDrawing);
});
