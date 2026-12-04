(() => {
  const watchJob = (job, prefix) => {
    if (!job) return;
    const message = document.querySelector(`#${prefix}-job-message`);
    const status = document.querySelector(`#${prefix}-job-status`);
    const progress = document.querySelector(`#${prefix}-job-progress`);
    const percent = document.querySelector(`#${prefix}-job-percent`);
    const poll = async () => {
      try {
        const response = await fetch(job.dataset.statusUrl, {
          headers: { Accept: "application/json" },
          cache: "no-store",
        });
        if (!response.ok) throw new Error("Could not check lesson progress.");
        const result = await response.json();
        if (message) message.textContent = result.message || "Generating your lesson…";
        if (status) status.textContent = (result.status || "queued").replaceAll("_", " ");
        if (progress) progress.style.width = `${Math.max(0, Math.min(100, result.progress || 0))}%`;
        if (percent) percent.textContent = `${Math.max(0, Math.min(100, result.progress || 0))}%`;
        if (result.status === "completed" || result.status === "failed") {
          window.location.assign(result.page_url || job.dataset.pageUrl);
          return;
        }
      } catch (error) {
        if (message) message.textContent = error.message || "Progress is temporarily unavailable.";
      }
      window.setTimeout(poll, 2000);
    };
    window.setTimeout(poll, 1200);
  };
  watchJob(document.querySelector("#video-generation-job"), "video");
  watchJob(document.querySelector("#storyboard-generation-job"), "storyboard");

  const player = document.querySelector("#video-lesson-player");
  const replay = document.querySelector("[data-video-replay]");
  const speed = document.querySelector("[data-video-speed]");
  const playerMessage = document.querySelector(".video-audio-note");
  if (player && replay) {
    replay.addEventListener("click", async () => {
      player.currentTime = 0;
      try {
        await player.play();
        if (playerMessage) playerMessage.textContent = "Playing from the beginning.";
      } catch {
        if (playerMessage) playerMessage.textContent = "Use the video player's Play control to start playback.";
      }
    });
  }
  if (player && speed) {
    speed.addEventListener("change", () => {
      player.playbackRate = Number(speed.value);
    });
  }
})();
