const revisionDocument = document.getElementById("revision-document");

if (revisionDocument) {
  revisionDocument.addEventListener("change", () => {
    revisionDocument.form.requestSubmit();
  });
}

document.querySelectorAll("[data-revision-submit]").forEach(form => {
  form.addEventListener("submit", event => {
    const submitter = event.submitter;
    if (!submitter) return;
    submitter.disabled = true;
    submitter.setAttribute("aria-busy", "true");
    if (submitter.name === "rating") {
      submitter.textContent = "Saving review…";
    } else {
      submitter.textContent = "Generating…";
    }
    if (!form.checkValidity()) event.preventDefault();
  });
});
