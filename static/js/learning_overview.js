const overview = document.querySelector(".learning-overview-heading");

if (overview) {
  const progress = document.getElementById("overview-progress");
  const completedCount = document.querySelector("[data-completed-count]");

  document.querySelectorAll("[data-topic-state-button]").forEach(button => {
    button.addEventListener("click", async () => {
      const enabled = button.dataset.enabled === "true";
      button.disabled = true;
      try {
        const response = await fetch(
          `/summaries/${window.location.pathname.split("/").pop()}/topic-state`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json", Accept: "application/json" },
            body: JSON.stringify({
              topic_title: button.dataset.topicTitle,
              action: button.dataset.action,
              enabled,
            }),
          },
        );
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Could not update this topic.");

        button.dataset.enabled = String(!enabled);
        button.setAttribute("aria-pressed", String(enabled));
        button.classList.toggle("is-selected", enabled);
        if (button.dataset.action === "save") {
          button.textContent = enabled ? "★ Saved topic" : "☆ Save important topic";
        } else {
          button.textContent = enabled ? "✓ Completed" : "Mark as completed";
        }
        if (progress) progress.value = result.completed_count;
        if (completedCount) completedCount.textContent = result.completed_count;
        const details = button.closest(".learning-topic");
        const completedBadge = details?.querySelector(".topic-completed-badge");
        if (button.dataset.action === "complete" && details) {
          if (enabled && !completedBadge) {
            const badge = document.createElement("span");
            badge.className = "topic-completed-badge";
            badge.textContent = "Completed";
            details.querySelector(".learning-topic-badges")?.append(badge);
          } else if (!enabled) {
            completedBadge?.remove();
          }
        }
      } catch (error) {
        window.alert(error.message);
      } finally {
        button.disabled = false;
      }
    });
  });

  document.querySelectorAll("[data-regenerate-form]").forEach(form => {
    form.addEventListener("submit", event => {
      const button = form.querySelector('button[type="submit"]');
      if (!button) return;
      button.disabled = true;
      button.textContent = "Regenerating from your notes…";
      button.setAttribute("aria-busy", "true");
      if (!form.checkValidity()) event.preventDefault();
    });
  });

  document.querySelector("[data-print-overview]")?.addEventListener("click", () => {
    window.print();
  });

  if (window.mermaid) {
    window.mermaid.initialize({
      startOnLoad: false,
      securityLevel: "strict",
      theme: "neutral",
      flowchart: { htmlLabels: false, curve: "linear" },
    });
    document.querySelectorAll(".mermaid-diagram").forEach(async (diagram, index) => {
      const source = diagram.querySelector(".diagram-source")?.textContent?.trim();
      const target = diagram.querySelector(".diagram-render");
      const error = diagram.querySelector(".diagram-error");
      if (!source || !target) return;
      try {
        const rendered = await window.mermaid.render(`studywise-diagram-${index}`, source);
        target.innerHTML = rendered.svg;
        target.hidden = false;
      } catch {
        if (error) error.hidden = false;
      }
    });
  } else {
    document.querySelectorAll(".diagram-error").forEach(error => {
      error.hidden = false;
    });
  }
}
