/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        surface: "hsl(var(--surface))",
        border: "hsl(var(--border))",
        maroon: { DEFAULT: "hsl(var(--maroon))", strong: "hsl(var(--maroon-strong))", soft: "hsl(var(--maroon-soft))" },
        signal: "hsl(var(--signal))",
        muted: { DEFAULT: "hsl(var(--muted))", foreground: "hsl(var(--muted-foreground))" }
      },
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"] },
      boxShadow: { insetLine: "inset 0 0 0 1px hsl(var(--border))" },
      keyframes: {
        "pulse-soft": { "0%, 100%": { opacity: "0.45" }, "50%": { opacity: "1" } },
        "scan": { "0%": { transform: "translateX(-110%)" }, "100%": { transform: "translateX(210%)" } }
      },
      animation: { "pulse-soft": "pulse-soft 1.7s ease-in-out infinite", scan: "scan 2.8s ease-in-out infinite" }
    }
  },
  plugins: []
};
