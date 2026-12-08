import { useEffect } from 'react';
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { ROLES } from './utils/constants';
import { ProtectedRoute } from './components/layout/ProtectedRoute';
import { PublicLayout } from './layouts/PublicLayout';
import { DashboardLayout } from './layouts/DashboardLayout';

import { LandingPage } from './pages/public/LandingPage';
import { AboutPage } from './pages/public/AboutPage';
import { LoginPage } from './pages/public/LoginPage';
import { RegisterPage } from './pages/public/RegisterPage';
import { ForgotPasswordPage } from './pages/public/ForgotPasswordPage';
import { ResetPasswordPage } from './pages/public/ResetPasswordPage';
import { UnauthorizedPage } from './pages/public/UnauthorizedPage';
import { NotFoundPage } from './pages/public/NotFoundPage';

import { ProfilePage } from './pages/common/ProfilePage';

import { AdminDashboardPage } from './pages/admin/AdminDashboardPage';
import { AdminUsersPage } from './pages/admin/AdminUsersPage';
import { AdminDatasetPage } from './pages/admin/AdminDatasetPage';
import { AdminPredictionsPage } from './pages/admin/AdminPredictionsPage';
import { AdminReviewsPage } from './pages/admin/AdminReviewsPage';
import { AdminModelPage } from './pages/admin/AdminModelPage';
import { AdminAnalyticsPage } from './pages/admin/AdminAnalyticsPage';
import { AdminSettingsPage } from './pages/admin/AdminSettingsPage';

import { OperatorDashboardPage } from './pages/operator/OperatorDashboardPage';
import { OperatorUploadPage } from './pages/operator/OperatorUploadPage';
import { PredictionResultPage } from './pages/operator/PredictionResultPage';
import { OperatorHistoryPage } from './pages/operator/OperatorHistoryPage';
import { OperatorAnalyticsPage } from './pages/operator/OperatorAnalyticsPage';

import { SupervisorDashboardPage } from './pages/supervisor/SupervisorDashboardPage';
import { SupervisorPendingPage } from './pages/supervisor/SupervisorPendingPage';
import { SupervisorReviewDetailPage } from './pages/supervisor/SupervisorReviewDetailPage';
import { SupervisorHistoryPage } from './pages/supervisor/SupervisorHistoryPage';

function ScrollToTop() {
  const { pathname, hash } = useLocation();

  useEffect(() => {
    if (!hash) {
      window.scrollTo(0, 0);
    }
  }, [pathname, hash]);

  return null;
}

export function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <ScrollToTop />
        <Routes>
          {/* Public Routes */}
          <Route element={<PublicLayout />}>
            <Route path="/" element={<LandingPage />} />
            <Route path="/about" element={<AboutPage />} />
            <Route path="/login" element={<LoginPage />} />
            <Route path="/register" element={<RegisterPage />} />
            <Route path="/forgot-password" element={<ForgotPasswordPage />} />
            <Route path="/reset-password" element={<ResetPasswordPage />} />
            <Route path="/unauthorized" element={<UnauthorizedPage />} />
          </Route>

          {/* Role 1: Admin Protected Routes */}
          <Route element={<ProtectedRoute allowedRoles={[ROLES.ADMIN]} />}>
            <Route element={<DashboardLayout headerTitle="Administrator Console" />}>
              <Route path="/admin" element={<Navigate to="/admin/dashboard" replace />} />
              <Route path="/admin/dashboard" element={<AdminDashboardPage />} />
              <Route path="/admin/users" element={<AdminUsersPage />} />
              <Route path="/admin/dataset" element={<AdminDatasetPage />} />
              <Route path="/admin/predictions" element={<AdminPredictionsPage />} />
              <Route path="/admin/reviews" element={<AdminReviewsPage />} />
              <Route path="/admin/model" element={<AdminModelPage />} />
              <Route path="/admin/analytics" element={<AdminAnalyticsPage />} />
              <Route path="/admin/settings" element={<AdminSettingsPage />} />
            </Route>
          </Route>

          {/* Role 2: Biomedical Waste Operator Protected Routes */}
          <Route element={<ProtectedRoute allowedRoles={[ROLES.OPERATOR]} />}>
            <Route element={<DashboardLayout headerTitle="Operator Inspection Workspace" />}>
              <Route path="/operator" element={<Navigate to="/operator/dashboard" replace />} />
              <Route path="/operator/dashboard" element={<OperatorDashboardPage />} />
              <Route path="/operator/upload" element={<OperatorUploadPage />} />
              <Route path="/operator/predictions/:id" element={<PredictionResultPage />} />
              <Route path="/operator/history" element={<OperatorHistoryPage />} />
              <Route path="/operator/analytics" element={<OperatorAnalyticsPage />} />
              <Route path="/operator/profile" element={<ProfilePage />} />
            </Route>
          </Route>

          {/* Role 3: Supervisor / Reviewer Protected Routes */}
          <Route element={<ProtectedRoute allowedRoles={[ROLES.SUPERVISOR]} />}>
            <Route element={<DashboardLayout headerTitle="Supervisor Verification Console" />}>
              <Route path="/supervisor" element={<Navigate to="/supervisor/dashboard" replace />} />
              <Route path="/supervisor/dashboard" element={<SupervisorDashboardPage />} />
              <Route path="/supervisor/pending" element={<SupervisorPendingPage />} />
              <Route path="/supervisor/reviews/:id" element={<SupervisorReviewDetailPage />} />
              <Route path="/supervisor/history" element={<SupervisorHistoryPage />} />
              <Route path="/supervisor/profile" element={<ProfilePage />} />
            </Route>
          </Route>

          {/* Catch-all 404 */}
          <Route element={<PublicLayout />}>
            <Route path="*" element={<NotFoundPage />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
