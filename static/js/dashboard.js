const chartCanvas = document.getElementById("progress-chart");

if (chartCanvas && window.studyProgress && window.Chart) {
  new Chart(chartCanvas, {
    type: "line",
    data: {
      labels: window.studyProgress.labels,
      datasets: [{
        data: window.studyProgress.scores,
        borderColor: "#7565d0",
        backgroundColor: "rgba(117, 101, 208, 0.1)",
        fill: true,
        tension: 0.35,
        pointRadius: 4,
        pointBackgroundColor: "#7565d0"
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, max: 100, ticks: { callback: value => `${value}%` } },
        x: { grid: { display: false } }
      }
    }
  });
}
