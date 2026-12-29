// 트랙 플레이어: ▶ 단추와 파형만 둔다. 파형을 누르면 그 자리부터 들린다. 한 번에 하나만 소리가 난다.
(() => {
  const clock = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2, "0");
  const box = e => e.target.closest && e.target.closest(".tt-player");
  const show = p => {
    const a = p.querySelector("audio"), all = +p.dataset.sec || a.duration || 0, t = a.currentTime;
    p.querySelector(".tt-time").textContent = clock(t) + " / " + clock(all);
    p.querySelector(".tt-pos").style.left = (all ? Math.min(t / all, 1) * 100 : 0) + "%";
    p.querySelector(".tt-seek").setAttribute("aria-valuenow", Math.round(t));
    const b = p.querySelector(".tt-play"); b.textContent = a.paused ? "▶" : "⏸"; b.setAttribute("aria-pressed", !a.paused);
  };
  const jump = (p, t) => {
    const a = p.querySelector("audio"), all = +p.dataset.sec || a.duration || 0;
    p.dataset.moved = 1; a.currentTime = Math.min(Math.max(t, 0), Math.max(all - 0.1, 0)); show(p);
  };
  const play = p => {
    const a = p.querySelector("audio");
    if (!a.paused) return a.pause();
    if (!p.dataset.moved && +p.dataset.from) jump(p, +p.dataset.from);  // 앞의 긴 무음은 건너뛴다
    a.play().catch(() => { p.querySelector(".tt-time").textContent = "재생하지 못했어요"; });
  };
  document.addEventListener("click", e => {
    const p = box(e);
    if (!p) return;
    if (e.target.closest(".tt-play")) play(p);
    const s = e.target.closest(".tt-seek");
    if (s) { const r = s.getBoundingClientRect(); jump(p, (e.clientX - r.left) / r.width * (+p.dataset.sec || 0)); if (p.querySelector("audio").paused) play(p); }
  });
  document.addEventListener("keydown", e => {
    const p = box(e);
    if (!p || !e.target.closest(".tt-seek") || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault(); jump(p, p.querySelector("audio").currentTime + (e.key === "ArrowLeft" ? -5 : 5));
  });
  for (const k of ["play", "pause", "timeupdate", "ended"]) document.addEventListener(k, e => {
    if (!(e.target instanceof HTMLMediaElement)) return;
    if (k === "play") document.querySelectorAll("audio").forEach(a => a !== e.target && a.pause());
    const p = box(e); if (p) show(p);
  }, true);
})();
