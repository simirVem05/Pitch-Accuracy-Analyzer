import { colors, fonts } from "./src/theme/tokens.js";

/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        ink: colors.ink,
        line: colors.line,
        fg: colors.text,
        violet: colors.violet,
        rose: colors.rose,
        sky: colors.sky,
      },
      fontFamily: { sans: fonts.sans, mono: fonts.mono },
      borderRadius: { panel: "1.25rem" },
      boxShadow: {
        panel: "0 1px 0 0 rgba(255,255,255,0.04) inset, 0 20px 40px -24px rgba(0,0,0,0.8)",
        glow: "0 0 0 1px rgba(167,139,250,0.35), 0 10px 40px -10px rgba(124,58,237,0.55)",
      },
      keyframes: {
        "fade-up": { from: { opacity: 0, transform: "translateY(6px)" }, to: { opacity: 1, transform: "none" } },
        bar: { "0%,100%": { transform: "scaleY(0.25)" }, "50%": { transform: "scaleY(1)" } },
      },
      animation: {
        "fade-up": "fade-up 420ms cubic-bezier(.2,.7,.2,1) both",
        bar: "bar 1.2s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
