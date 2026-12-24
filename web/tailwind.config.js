/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Monaco', 'Consolas', 'monospace'],
      },
      colors: {
        obsidian: {
          950: '#050608',
          900: '#0a0c10',
          850: '#0f1218',
          800: '#151922',
          750: '#1c222e',
          700: '#273041',
        },
        prime: {
          ice: '#93b4ff',
          glow: '#b4ccff',
          dim: '#4d6599',
        },
      },
    },
  },
  plugins: [],
};
