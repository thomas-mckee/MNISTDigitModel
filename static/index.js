const canvas = document.getElementById('myCanvas');
const ctx = canvas.getContext('2d');
const predictionText = document.getElementById('prediction')

ctx.fillStyle = 'black';
ctx.fillRect(0, 0, canvas.width, canvas.height);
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
    ctx.strokeStyle = 'white';

    predictionText.textContent = "Prediction: _" 
}

function submitDrawing() {
    canvas.toBlob(function(blob) {
        const formData = new FormData();
        formData.append('image', blob, 'drawing.png');

        fetch('/predict', {
            method: 'POST',
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            predictionText.textContent = "Prediction: " + data.prediction;
        })
        .catch(err => {
            predictionText.textContent = "Error: " + err.message;
        });
    }, 'image/png');  
}
