// predictor/static/predictor/js/realtime.js
document.addEventListener('DOMContentLoaded', function () {
  const ctx = document.getElementById('mainChart').getContext('2d');
  let chart = null;

  function drawChart(data) {
    if (chart) chart.destroy();

    const type = data.chart_type || 'bar';
    const cfg = {
      type: type === 'pie' ? 'pie' : (type === 'line' ? 'line' : 'bar'),
      data: {
        labels: data.labels,
        datasets: [{
          label: data.title || '',
          data: data.values,
          fill: false,
          lineTension: 0,
          pointRadius: 3
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        legend: { display: (type === 'pie') },
        tooltips: { mode: 'index', intersect: false }
      }
    };
    chart = new Chart(ctx, cfg);
  }

  async function loadData() {
    const sel = document.getElementById('graph-select').value;
    const start = document.getElementById('start').value;
    const end = document.getElementById('end').value;

    let url = `/predictor/api/realtime-data/?type=${encodeURIComponent(sel)}`;
    if (start) url += `&start=${encodeURIComponent(start)}`;
    if (end) url += `&end=${encodeURIComponent(end)}`;

    try {
      const res = await fetch(url);
      const json = await res.json();
      if (json.error) {
        alert("API error: " + json.error);
        return;
      }
      drawChart(json);
    } catch (e) {
      alert("Failed to fetch chart data: " + e);
    }
  }

  document.getElementById('load-btn').addEventListener('click', loadData);

  // load initial graph
  loadData();
});
