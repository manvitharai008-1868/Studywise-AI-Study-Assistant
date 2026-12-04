const quizGeneratorForm = document.getElementById("quiz-generator-form");

if (quizGeneratorForm) {
  quizGeneratorForm.addEventListener("submit", () => {
    const button = document.getElementById("generate-quiz-button");
    const loading = document.getElementById("quiz-generation-loading");
    const label = quizGeneratorForm.querySelector(".quiz-generate-label");

    button.disabled = true;
    button.setAttribute("aria-busy", "true");
    label.hidden = true;
    loading.hidden = false;
  });
}
