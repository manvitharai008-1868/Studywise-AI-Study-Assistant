const documentForm = document.getElementById("overview-document-form");
const documentSelect = document.getElementById("summary-document");

if (documentForm && documentSelect) {
  documentSelect.addEventListener("change", () => documentForm.requestSubmit());
}

const subjectSelect = document.getElementById("overview-subject");
const customSubject = document.getElementById("overview-custom-subject");
const customSubjectLabel = document.getElementById("custom-subject-label");
if (subjectSelect && customSubject && customSubjectLabel) {
  const updateCustomSubject = () => {
    const showCustomSubject = subjectSelect.value === "other";
    customSubject.hidden = !showCustomSubject;
    customSubjectLabel.hidden = !showCustomSubject;
    customSubject.required = showCustomSubject;
  };
  subjectSelect.addEventListener("change", updateCustomSubject);
  updateCustomSubject();
}

const overviewForm = document.getElementById("summary-form");
if (overviewForm) {
  overviewForm.addEventListener("submit", () => {
    const button = document.getElementById("generate-summary-button");
    const loading = document.getElementById("summary-loading");
    const label = overviewForm.querySelector(".generate-label");
    if (!button || !loading || !label) return;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    label.hidden = true;
    loading.hidden = false;
  });
}

const quickSummaryForm = document.getElementById("quick-summary-form");
if (quickSummaryForm) {
  quickSummaryForm.addEventListener("submit", () => {
    const button = quickSummaryForm.querySelector('button[type="submit"]');
    if (!button) return;
    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    button.textContent = "Generating quick summary…";
  });
}
