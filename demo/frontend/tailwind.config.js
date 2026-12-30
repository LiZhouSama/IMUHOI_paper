/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        studio: {
          bg: '#090C11',
          panel: 'rgba(17, 22, 31, 0.84)',
          elevated: '#141B26',
          border: 'rgba(255, 255, 255, 0.08)',
        },
        cyan: {
          400: '#22D3EE',
        },
        amber: {
          500: '#F59E0B',
        },
        emerald: {
          500: '#10B981',
        },
        rose: {
          500: '#F43F5E',
        },
        violet: {
          400: '#A78BFA',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'monospace'],
      },
      boxShadow: {
        glass: '0 12px 36px -8px rgba(0, 0, 0, 0.65), inset 0 1px 0 rgba(255, 255, 255, 0.06)',
        glowCyan: '0 0 20px rgba(34, 211, 238, 0.25)',
        glowRose: '0 0 22px rgba(244, 63, 94, 0.35)',
        glowEmerald: '0 0 18px rgba(16, 185, 129, 0.28)',
      },
    },
  },
  plugins: [],
};
