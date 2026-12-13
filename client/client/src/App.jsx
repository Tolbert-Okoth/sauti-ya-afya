import { Navigate, Route, Routes } from 'react-router-dom';
import Door from './screens/Door';
import Today from './screens/Today';
import Visit from './screens/visit/Visit';
import Queue from './screens/clinic/Queue';
import Trends from './screens/clinic/Trends';

// No sign-in: the first screen asks where the person is working. Old addresses
// (/chw, /doctor, /doctor/analytics) still land on the right screen.
export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Door />} />
      <Route path="/today" element={<Today />} />
      <Route path="/visit" element={<Visit />} />
      <Route path="/clinic" element={<Queue />} />
      <Route path="/clinic/trends" element={<Trends />} />
      <Route path="/chw" element={<Navigate to="/today" replace />} />
      <Route path="/doctor" element={<Navigate to="/clinic" replace />} />
      <Route path="/doctor/patients" element={<Navigate to="/clinic" replace />} />
      <Route path="/doctor/analytics" element={<Navigate to="/clinic/trends" replace />} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
