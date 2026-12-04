import type { ReactNode } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { Spinner } from "./components/ui";
import { HOME, useAuth } from "./lib/auth";
import type { Role } from "./lib/types";
import About from "./pages/About";
import Login from "./pages/Login";
import AuditPage from "./pages/admin/Audit";
import Learning from "./pages/admin/Learning";
import ModelPanel from "./pages/admin/ModelPanel";
import UsersPage from "./pages/admin/Users";
import AssistantHome from "./pages/asistente/Home";
import Agenda from "./pages/asistente/Agenda";
import UploadStudy from "./pages/asistente/UploadStudy";
import Analysis from "./pages/medico/Analysis";
import DoctorHome from "./pages/medico/Home";
import PatientDetail from "./pages/PatientDetail";
import PatientsList from "./pages/PatientsList";
import MyAppointments from "./pages/paciente/MyAppointments";
import MyHistory from "./pages/paciente/MyHistory";

function Guard({ roles, children }: { roles?: Role[]; children: ReactNode }) {
  const { user, ready } = useAuth();
  if (!ready) return <Spinner />;
  if (!user) return <Navigate to="/login" replace />;
  if (roles && !roles.includes(user.rol)) return <Navigate to={HOME[user.rol]} replace />;
  return <>{children}</>;
}

export default function App() {
  const { user, ready } = useAuth();
  return (
    <Routes>
      <Route path="/login" element={ready && user ? <Navigate to={HOME[user.rol]} replace /> : <Login />} />
      <Route element={<Guard><Layout /></Guard>}>
        <Route path="/medico" element={<Guard roles={["medico"]}><DoctorHome /></Guard>} />
        <Route path="/medico/analisis" element={<Guard roles={["medico"]}><Analysis /></Guard>} />
        <Route path="/medico/analisis/:studyId" element={<Guard roles={["medico"]}><Analysis /></Guard>} />
        <Route path="/medico/pacientes" element={<Guard roles={["medico"]}><PatientsList /></Guard>} />
        <Route path="/medico/pacientes/:id" element={<Guard roles={["medico"]}><PatientDetail /></Guard>} />
        <Route path="/medico/agenda" element={<Guard roles={["medico"]}><Agenda /></Guard>} />

        <Route path="/asistente" element={<Guard roles={["asistente"]}><AssistantHome /></Guard>} />
        <Route path="/asistente/agenda" element={<Guard roles={["asistente"]}><Agenda /></Guard>} />
        <Route path="/asistente/pacientes" element={<Guard roles={["asistente"]}><PatientsList /></Guard>} />
        <Route path="/asistente/pacientes/:id" element={<Guard roles={["asistente"]}><PatientDetail /></Guard>} />
        <Route path="/asistente/estudios" element={<Guard roles={["asistente"]}><UploadStudy /></Guard>} />

        <Route path="/paciente" element={<Guard roles={["paciente"]}><MyHistory /></Guard>} />
        <Route path="/paciente/citas" element={<Guard roles={["paciente"]}><MyAppointments /></Guard>} />

        <Route path="/admin" element={<Guard roles={["admin"]}><UsersPage /></Guard>} />
        <Route path="/admin/modelo" element={<Guard roles={["admin"]}><ModelPanel /></Guard>} />
        <Route path="/admin/aprendizaje" element={<Guard roles={["admin"]}><Learning /></Guard>} />
        <Route path="/admin/auditoria" element={<Guard roles={["admin"]}><AuditPage /></Guard>} />

        <Route path="/acerca-del-modelo" element={<About />} />
      </Route>
      <Route path="*" element={<Navigate to={user ? HOME[user.rol] : "/login"} replace />} />
    </Routes>
  );
}
