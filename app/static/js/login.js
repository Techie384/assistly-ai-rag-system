/* Assistly Login Gate interactions */

document.addEventListener("DOMContentLoaded", () => {
  const tabs = document.querySelectorAll(".auth-tab");
  const loginForm = document.getElementById("loginForm");
  const registerForm = document.getElementById("registerForm");
  const fillDemoBtn = document.getElementById("fillDemoBtn");

  tabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const target = tab.dataset.tab;
      tabs.forEach((t) => t.classList.toggle("is-active", t === tab));
      if (target === "register") {
        loginForm.classList.add("is-hidden");
        registerForm.classList.remove("is-hidden");
      } else {
        registerForm.classList.add("is-hidden");
        loginForm.classList.remove("is-hidden");
      }
    });
  });

  document.querySelectorAll(".toggle-vis").forEach((btn) => {
    btn.addEventListener("click", () => {
      const input = document.getElementById(btn.dataset.target);
      if (!input) return;
      const isPassword = input.type === "password";
      input.type = isPassword ? "text" : "password";
      btn.textContent = isPassword ? "Hide" : "Show";
    });
  });

  if (fillDemoBtn) {
    fillDemoBtn.addEventListener("click", () => {
      const emailInput = document.getElementById("loginEmail");
      const passInput = document.getElementById("loginPassword");
      const demoCode = document.querySelector(".demo-helper code")?.textContent || "";
      const [demoEmail, demoPass] = demoCode.split("/").map((s) => s.trim());
      if (emailInput && demoEmail) emailInput.value = demoEmail;
      if (passInput && demoPass) passInput.value = demoPass;
    });
  }

  // Subtle blueprint node pulse animation on the left showcase
  const bpNodes = document.querySelectorAll(".bp-node");
  if (bpNodes.length) {
    let idx = 0;
    setInterval(() => {
      bpNodes.forEach((n, i) => n.classList.toggle("active", i === idx));
      idx = (idx + 1) % bpNodes.length;
    }, 1800);
  }
});
