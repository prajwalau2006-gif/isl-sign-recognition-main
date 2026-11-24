import { NavLink, Route, Routes } from "react-router-dom";
import { BarChart3, BookOpen, Camera, GraduationCap, Info, MessagesSquare, Upload } from "lucide-react";
import LivePage from "./pages/Live";
import ConversePage from "./pages/Converse";
import TeachPage from "./pages/Teach";
import UploadPage from "./pages/UploadVideo";
import InsightsPage from "./pages/Insights";
import DictionaryPage from "./pages/Dictionary";
import AboutPage from "./pages/About";

const NAV = [
  { to: "/", label: "Live", icon: Camera },
  { to: "/converse", label: "Converse", icon: MessagesSquare },
  { to: "/teach", label: "Teach a sign", icon: GraduationCap },
  { to: "/upload", label: "Video", icon: Upload },
  { to: "/insights", label: "Insights", icon: BarChart3 },
  { to: "/dictionary", label: "Dictionary", icon: BookOpen },
  { to: "/about", label: "About", icon: Info },
];

export default function App() {
  return (
    <div className="flex h-full">
      <aside className="hidden w-60 shrink-0 flex-col border-r border-line bg-white px-4 py-6 md:flex">
        <div className="mb-8 px-2">
          <div className="text-lg font-bold tracking-tight">🤟 SignBridge</div>
          <div className="text-xs text-ink-2">Indian Sign Language · real time</div>
        </div>
        <nav className="flex flex-col gap-1">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} end={to === "/"}
              className={({ isActive }) => `flex items-center gap-3 rounded-xl px-3 py-2 text-sm font-medium transition ${isActive ? "bg-brand/10 text-brand" : "text-ink-2 hover:bg-surface hover:text-ink"}`}>
              <Icon size={18} /> {label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto px-2 text-[11px] leading-relaxed text-muted">
          Video never leaves this computer and is never stored. RVCE · EL Phase 2
        </div>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <nav className="flex gap-1 overflow-x-auto border-b border-line bg-white px-3 py-2 md:hidden">
          {NAV.map(({ to, label }) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => `whitespace-nowrap rounded-lg px-3 py-1.5 text-sm ${isActive ? "bg-brand/10 text-brand" : "text-ink-2"}`}>{label}</NavLink>
          ))}
        </nav>
        <main className="min-w-0 flex-1 overflow-y-auto px-5 py-6 md:px-8">
          <Routes>
            <Route path="/" element={<LivePage />} />
            <Route path="/converse" element={<ConversePage />} />
            <Route path="/teach" element={<TeachPage />} />
            <Route path="/upload" element={<UploadPage />} />
            <Route path="/insights" element={<InsightsPage />} />
            <Route path="/dictionary" element={<DictionaryPage />} />
            <Route path="/about" element={<AboutPage />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}
