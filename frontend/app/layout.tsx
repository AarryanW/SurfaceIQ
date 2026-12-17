import "./globals.css";

export const metadata = {
  title: "SurfaceIQ | Industrial Inspection",
  description: "AI-assisted steel surface defect inspection and analytics.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
