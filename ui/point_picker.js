export default function ({ parentElement, data, setTriggerValue }) {
    const surface = parentElement.querySelector(".point-picker");
    const image = surface.querySelector("img");
    const markers = surface.querySelector(".markers");
    if (image.getAttribute("src") !== data.image) image.src = data.image;
    surface.style.aspectRatio = `${data.width} / ${data.height}`;
    surface.dataset.active = String(Boolean(data.target));

    function positionMarker(marker, x, y) {
        marker.style.left = `${100 * (x + 0.5) / data.width}%`;
        marker.style.top = `${100 * (y + 0.5) / data.height}%`;
    }

    function sendPoint(key, x, y) {
        setTriggerValue("point", { upload: data.upload, key, x, y });
    }

    function imagePosition(event) {
        const bounds = image.getBoundingClientRect();
        return [
            (event.clientX - bounds.left) * data.width / bounds.width,
            (event.clientY - bounds.top) * data.height / bounds.height,
        ];
    }

    function clamp(value, limit) {
        return Math.min(limit - 1, Math.max(0, Math.floor(value)));
    }

    markers.replaceChildren(...data.points.map(({ key, x, y, number, label }) => {
        const marker = document.createElement("span");
        marker.className = "marker";
        positionMarker(marker, x, y);
        marker.textContent = number;
        marker.title = label;

        let drag;
        function dragPosition(event) {
            const [px, py] = imagePosition(event);
            return [clamp(px + drag.offsetX, data.width), clamp(py + drag.offsetY, data.height)];
        }

        marker.onpointerdown = (event) => {
            if (event.button !== 0 || drag) return;
            event.preventDefault();
            const [px, py] = imagePosition(event);
            drag = { id: event.pointerId, offsetX: x - px, offsetY: y - py };
            marker.setPointerCapture(event.pointerId);
        };
        marker.onpointermove = (event) => {
            if (event.pointerId === drag?.id) positionMarker(marker, ...dragPosition(event));
        };
        marker.onpointerup = (event) => {
            if (event.pointerId !== drag?.id) return;
            const [nextX, nextY] = dragPosition(event);
            drag = undefined;
            if (nextX !== Math.floor(x) || nextY !== Math.floor(y)) {
                positionMarker(marker, nextX, nextY);
                sendPoint(key, nextX, nextY);
            } else {
                positionMarker(marker, x, y);
            }
        };
        marker.onlostpointercapture = () => {
            if (!drag) return;
            drag = undefined;
            positionMarker(marker, x, y);
        };
        return marker;
    }));

    surface.onclick = (event) => {
        if (!data.target || event.target !== image) return;
        const [x, y] = imagePosition(event);
        sendPoint(data.target, clamp(x, data.width), clamp(y, data.height));
    };

    return () => { surface.onclick = null; };
}
