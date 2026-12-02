export default function ({ parentElement, data, setTriggerValue }) {
    const surface = parentElement.querySelector(".point-picker");
    const image = surface.querySelector("img");
    const markers = surface.querySelector(".markers");
    if (image.getAttribute("src") !== data.image) image.src = data.image;
    surface.style.aspectRatio = `${data.width} / ${data.height}`;
    surface.dataset.active = String(Boolean(data.target));

    markers.replaceChildren(...data.points.map(({ x, y, number, label }) => {
        const marker = document.createElement("span");
        marker.className = "marker";
        marker.style.left = `${100 * (x + 0.5) / data.width}%`;
        marker.style.top = `${100 * (y + 0.5) / data.height}%`;
        marker.textContent = number;
        marker.title = label;
        return marker;
    }));

    surface.onclick = (event) => {
        if (!data.target) return;
        const bounds = image.getBoundingClientRect();
        const x = Math.floor((event.clientX - bounds.left) * data.width / bounds.width);
        const y = Math.floor((event.clientY - bounds.top) * data.height / bounds.height);
        setTriggerValue("point", { upload: data.upload, key: data.target, x, y });
    };

    return () => { surface.onclick = null; };
}
