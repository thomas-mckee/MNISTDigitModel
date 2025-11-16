const canvas = document.getElementById('myCanvas');
const ctx = canvas.getContext('2d');
const predBox = document.getElementById('prediction')

// Initialize: fill black background
ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);

// Drawing config: white stroke
ctx.strokeStyle = 'white';
ctx.lineWidth = 15;
ctx.lineCap = 'round';

let drawing = false;

canvas.addEventListener('mousedown', (e) => {
    drawing = true;
    const [x, y] = getCanvasCoords(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
});

canvas.addEventListener('mousemove', (e) => {
    if (!drawing) return;
    const [x, y] = getCanvasCoords(e);
    ctx.lineTo(x, y);
    ctx.stroke();
});

canvas.addEventListener('mouseup', () => {
    drawing = false;
});

function getCanvasCoords(e) {
    // Scale mouse coords to actual 28x28 canvas space
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return [
        (e.clientX - rect.left) * scaleX,
        (e.clientY - rect.top) * scaleY
    ];
}

function clearCanvas() {
    ctx.fillStyle = 'black';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = 'white'; // Restore stroke after clearing

    predictionBox.textContent = "Prediction: _" 
}

function submitDrawing() {
    const dataURL = canvas.toDataURL('image/png');
    const predBox = document.getElementById('prediction');

    fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ image: dataURL })
    })
    .then(res => res.json())
    .then(data => {
        predBox.textContent = "Prediction: " + data.prediction;
    })
    .catch(err => {
        predBox.textContent = "Error: " + err.message;
    });
}
