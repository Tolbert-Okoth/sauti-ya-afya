import { Navigate, Route, Routes } from 'react-router-dom';
import Door from './screens/Door';
import Today from './screens/Today';
import Visit from './screens/visit/Visit';
import Queue from './screens/clinic/Queue';
import Trends from './screens/clinic/Trends';
import { hasAccessCode } from './lib/access';

// Every screen past the first needs the clinic access code on this phone; without it, back to the first screen.
function WithCode({ children }) {
  return hasAccessCode() ? children : <Navigate to="/" replace />;
}

// No logins: the first screen asks for the clinic access code once per phone, then where the person is working.
// Old addresses (/chw, /doctor, /doctor/analytics) still land on the right screen.
export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Door />} />
      <Route path="/today" element={<WithCode><Today /></WithCode>} />
      <Route path="/visit" element={<WithCode><Visit /></WithCode>} />
      <Route path="/clinic" element={<WithCode><Queue /></WithCode>} />
      <Route path="/clinic/trends" element={<WithCode><Trends /></WithCode>} />
      <Route path="/chw" element={<Navigate to="/today" replace />} />
      <Route path="/doctor" element={<Navigate to="/clinic" replace />} />
      <Route path="/doctor/patients" element={<Navigate to="/clinic" replace />} />
      <Route path="/doctor/analytics" element={<Navigate to="/clinic/trends" replace />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
