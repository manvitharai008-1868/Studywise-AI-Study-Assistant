const sidebar = document.getElementById("app-sidebar");
const mobileMenu = document.querySelector(".mobile-menu");
const sidebarScrim = document.querySelector(".sidebar-scrim");

function closeSidebar() {
  if (!sidebar || !mobileMenu || !sidebarScrim) return;
  sidebar.classList.remove("is-open");
  sidebarScrim.classList.remove("is-visible");
  mobileMenu.setAttribute("aria-expanded", "false");
}

if (sidebar && mobileMenu && sidebarScrim) {
  mobileMenu.addEventListener("click", () => {
    const isOpen = sidebar.classList.toggle("is-open");
    sidebarScrim.classList.toggle("is-visible", isOpen);
    mobileMenu.setAttribute("aria-expanded", String(isOpen));
  });

  sidebarScrim.addEventListener("click", closeSidebar);
  sidebar.querySelectorAll("a").forEach(link => link.addEventListener("click", closeSidebar));
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") closeSidebar();
  });
}

const localAiStatus = document.getElementById("local-ai-status");
const localAiStatusText = document.getElementById("local-ai-status-text");

if (localAiStatus && localAiStatusText) {
  async function refreshLocalAiStatus() {
    try {
      const response = await fetch(localAiStatus.dataset.statusUrl, {
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!response.ok) throw new Error("Status request failed");
      const status = await response.json();
      localAiStatus.classList.toggle("is-ready", status.ready === true);
      localAiStatus.classList.toggle("is-unavailable", status.ready !== true);
      localAiStatus.classList.remove("is-checking");
      localAiStatusText.textContent = status.message || "Local AI status unavailable";
      localAiStatus.title = localAiStatusText.textContent;
    } catch {
      localAiStatus.classList.remove("is-checking", "is-ready");
      localAiStatus.classList.add("is-unavailable");
      localAiStatusText.textContent = "Local AI status unavailable";
      localAiStatus.title = "Could not read the local AI status.";
    }
  }

  refreshLocalAiStatus();
  window.setInterval(refreshLocalAiStatus, 30000);
}

const fileInput = document.getElementById("document-upload");
const dropZone = document.getElementById("drop-zone");
const fileName = document.getElementById("upload-file-name");

function showSelectedFile(file) {
  if (!fileName || !file) return;
  fileName.textContent = file.name;
}

if (fileInput) {
  fileInput.addEventListener("change", () => showSelectedFile(fileInput.files[0]));
}

if (dropZone && fileInput) {
  ["dragenter", "dragover"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
      event.preventDefault();
      dropZone.classList.add("is-dragging");
    });
  });

  ["dragleave", "drop"].forEach(eventName => {
    dropZone.addEventListener(eventName, event => {
      event.preventDefault();
      dropZone.classList.remove("is-dragging");
    });
  });

  dropZone.addEventListener("drop", event => {
    const [file] = event.dataTransfer.files;
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    fileInput.files = transfer.files;
    showSelectedFile(file);
  });
}

document.querySelectorAll("form[data-confirm]").forEach(form => {
  form.addEventListener("submit", event => {
    if (!window.confirm(form.dataset.confirm)) event.preventDefault();
  });
});
