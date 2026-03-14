document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('fileInput');
    const btnImgUpload = document.getElementById('btnImgUpload');
    const btnVidUpload = document.getElementById('btnVidUpload');
    const dropZone = document.getElementById('dropZone');
    const loading = document.getElementById('loading');
    const resultsSection = document.getElementById('results');
    const historyTable = document.getElementById('historyTable');

    let mode = 'image';
    let chart = null;

    // Load History
    fetchHistory();

    btnImgUpload.addEventListener('click', () => {
        mode = 'image';
        fileInput.accept = "image/*";
        fileInput.click();
    });

    btnVidUpload.addEventListener('click', () => {
        mode = 'video';
        fileInput.accept = "video/*";
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleUpload(e.target.files[0]);
        }
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('border-primary');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('border-primary');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('border-primary');
        if (e.dataTransfer.files.length > 0) {
            const file = e.dataTransfer.files[0];
            mode = file.type.startsWith('video') ? 'video' : 'image';
            handleUpload(file);
        }
    });

    async function handleUpload(file) {
        const formData = new FormData();
        formData.append('file', file);

        loading.classList.remove('d-none');
        resultsSection.classList.add('d-none');

        try {
            const endpoint = mode === 'image' ? '/upload_image' : '/upload_video';
            const response = await fetch(`http://localhost:5000${endpoint}`, {
                method: 'POST',
                body: formData
            });

            const data = await response.json();
            displayResults(data);
            fetchHistory();
        } catch (error) {
            console.error('Error uploading file:', error);
            alert('Failed to connect to backend server. Ensure Flask is running.');
        } finally {
            loading.classList.add('d-none');
        }
    }

    function displayResults(data) {
        resultsSection.classList.remove('d-none');
        document.getElementById('resFaces').innerText = data.faces_detected;

        const prob = data.deepfake_probability * 100;
        document.getElementById('resConfidence').innerText = `${prob.toFixed(1)}%`;

        const verdictEl = document.getElementById('resVerdict');
        verdictEl.innerText = data.result;
        verdictEl.className = data.result === 'FAKE' ? 'fw-bold text-danger' : 'fw-bold text-success';

        // Update Heatmap
        const heatmapContainer = document.getElementById('heatmapContainer');
        if (data.heatmap_url) {
            heatmapContainer.innerHTML = `<img src="http://localhost:5000${data.heatmap_url}" class="img-fluid rounded-3 shadow" alt="Heatmap">`;
        } else {
            heatmapContainer.innerHTML = `<div class="placeholder-img bg-secondary rounded-3 py-5"><p class="text-dark">No Heatmap Available for this type</p></div>`;
        }

        // Update Chart
        updateChart(prob);

        // Scroll to results
        resultsSection.scrollIntoView({ behavior: 'smooth' });
    }

    function updateChart(prob) {
        const ctx = document.getElementById('probChart').getContext('2d');

        if (chart) chart.destroy();

        chart = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['Fake Probability', 'Real Probability'],
                datasets: [{
                    data: [prob, 100 - prob],
                    backgroundColor: ['#f87171', '#4ade80'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#f8fafc' } }
                }
            }
        });
    }

    async function fetchHistory() {
        try {
            const response = await fetch('http://localhost:5000/history');
            const data = await response.json();

            historyTable.innerHTML = '';
            data.forEach(item => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><span class="text-truncate d-inline-block" style="max-width: 150px;">${item.file}</span></td>
                    <td>${item.faces_detected}</td>
                    <td>${(item.probability * 100).toFixed(1)}%</td>
                    <td><span class="fw-bold ${item.result === 'FAKE' ? 'text-danger' : 'text-success'}">${item.result}</span></td>
                    <td>${new Date(item.timestamp).toLocaleString()}</td>
                `;
                historyTable.appendChild(tr);
            });
        } catch (error) {
            console.error('Error fetching history:', error);
        }
    }
});
