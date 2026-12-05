try {
  const choice = localStorage.getItem("rwsp-theme");
  if (choice === "light" || choice === "dark")
    document.documentElement.dataset.theme = choice;
} catch {
  /* System preference remains available through CSS. */
}
