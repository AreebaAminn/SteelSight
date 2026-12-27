"use strict";

// The full navigation, data table and a fixed preview also work without scripts.
const header = document.querySelector(".topbar");
const menu = header.querySelector(".menu");
const nav = header.querySelector("nav");
const compact = window.matchMedia("(max-width: 1000px)");
const links = [...nav.querySelectorAll("a")];
const sections = links.map(link => document.querySelector(link.hash));

function setMenu(open) {
  menu.hidden = !compact.matches;
  nav.hidden = compact.matches && !open;
  menu.setAttribute("aria-expanded", String(open));
}
header.classList.add("enhanced");
setMenu(false);
menu.addEventListener("click", () => {
  setMenu(nav.hidden);
  if (!nav.hidden) links[0].focus();
});
compact.addEventListener("change", () => setMenu(false));
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && compact.matches && !nav.hidden) {
    setMenu(false);
    menu.focus();
  }
});
document.addEventListener("click", event => {
  if (!menu.contains(event.target)) setMenu(false);
});
header.addEventListener("focusout", event => {
  if (event.relatedTarget && !header.contains(event.relatedTarget)) setMenu(false);
});

function highlightSection() {
  const threshold = header.offsetHeight + 65;
  const current = sections.filter(section => section.getBoundingClientRect().top <= threshold).pop();
  const bottom = Math.ceil(scrollY + innerHeight) >= document.documentElement.scrollHeight;
  const active = bottom ? sections.at(-1) : current || sections[0];
  for (const link of links) {
    if (link.hash === "#" + active.id) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  }
}
window.addEventListener("scroll", highlightSection, {passive: true});
window.addEventListener("resize", highlightSection);
highlightSection();

// Read the visible source table so the chart cannot drift from the numbers.
const bars = document.querySelector("#bars");
const selector = document.querySelector(".segmented");
const buttons = [...selector.querySelectorAll("button")];
const notes = [
  "AP50 requires at least 50% overlap between predicted and reference boxes.",
  "AP75 requires at least 75% overlap. Crazing shows the greatest difficulty with tight localization.",
  document.querySelector("#chart-note").textContent
];
function drawChart(column) {
  const rows = [...document.querySelectorAll(".chart tbody tr")];
  bars.replaceChildren(...rows.map(row => {
    const line = document.createElement("div");
    line.className = "bar";
    const name = document.createElement("span");
    name.textContent = row.cells[0].textContent;
    const bar = document.createElement("progress");
    bar.setAttribute("aria-hidden", "true");
    const value = document.createElement("strong");
    value.textContent = row.cells[column].textContent;
    bar.value = Number(value.textContent);
    line.append(name, bar, value);
    return line;
  }));
  for (const button of buttons) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.column) === column));
  }
  document.querySelector("#chart-note").textContent = notes[column - 1];
}
for (const button of buttons) {
  button.addEventListener("click", () => drawChart(Number(button.dataset.column)));
}
drawChart(3);
selector.hidden = bars.hidden = false;
document.querySelector(".chart details").open = false;

// Local illustrations only. These scores and rectangles are hand-authored examples.
const example = document.querySelector("#example");
const sample = document.querySelector("#sample");
const textures = document.querySelectorAll(".samples img");
const overlay = document.querySelector("#overlay");
const toggle = document.querySelector("#boxes");
function showExample() {
  const selected = example.selectedOptions[0];
  sample.src = textures[selected.value].src;
  sample.alt = "Simulated steel texture illustrating " + selected.text.toLowerCase();
  document.querySelector("#type").textContent = selected.text;
  document.querySelector("#score").textContent = selected.dataset.score + "%";
  const rectangle = document.querySelector("#region");
  selected.dataset.box.split(" ").forEach((value, index) => {
    rectangle.setAttribute(["x", "y", "width", "height"][index], value);
  });
}
example.addEventListener("change", showExample);
toggle.addEventListener("click", () => {
  const visible = toggle.getAttribute("aria-pressed") !== "true";
  overlay.toggleAttribute("hidden", !visible);
  toggle.setAttribute("aria-pressed", String(visible));
});
showExample();
document.querySelector(".tools").hidden = false;
