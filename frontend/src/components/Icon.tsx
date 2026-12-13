// Hand-drawn 1.5px stroke icons. No icon library and no emoji: a small
// consistent set in the right weight does more for the look than 1000 glyphs
// at the wrong one.

interface Props {
  name: keyof typeof paths;
  size?: number;
  className?: string;
}

const paths = {
  book: "M4 19.5V5a2 2 0 0 1 2-2h12v18H6a2 2 0 0 1-2-1.5Zm2 0h12M8 7h7M8 10h5",
  file: "M14 3v5h5M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5Z",
  upload: "M12 15V4m0 0L8 8m4-4 4 4M5 17v2a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-2",
  send: "M4 12h15m0 0-6-6m6 6-6 6",
  quote: "M8 6H5a2 2 0 0 0-2 2v3h5V6Zm11 0h-3a2 2 0 0 0-2 2v3h5V6ZM3 11v3a4 4 0 0 0 4 4m7-7v3a4 4 0 0 0 4 4",
  search: "M11 18a7 7 0 1 0 0-14 7 7 0 0 0 0 14Zm5-2 5 5",
  plus: "M12 5v14M5 12h14",
  trash: "M4 7h16M9 7V5a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2m-8 0 1 13h8l1-13",
  sun: "M12 17a5 5 0 1 0 0-10 5 5 0 0 0 0 10Zm0-14v2m0 16v2M3 12h2m14 0h2M5.6 5.6l1.4 1.4m10 10 1.4 1.4m0-12.8-1.4 1.4m-10 10-1.4 1.4",
  moon: "M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5Z",
  logout: "M15 17l5-5-5-5m5 5H9m2 8H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h5",
  chevron: "M9 6l6 6-6 6",
  check: "M5 13l4 4L19 7",
  alert: "M12 9v4m0 3h.01M10.3 4.3 2.6 18a1.6 1.6 0 0 0 1.4 2.4h16a1.6 1.6 0 0 0 1.4-2.4L13.7 4.3a1.6 1.6 0 0 0-2.8 0Z",
  clock: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18Zm0-13v5l3.5 2",
  layers: "M12 3 3 8l9 5 9-5-9-5ZM3 13l9 5 9-5M3 17l9 5 9-5",
} as const;

export function Icon({ name, size = 16, className }: Props) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      <path d={paths[name]} />
    </svg>
  );
}
