import { createContext, useCallback, useEffect, useMemo, useState } from 'react';
import {
  clearStoredToken,
  getStoredToken,
  saveStoredToken,
} from '../services/api';
import {
  fetchCurrentUser,
  loginRequest,
  logoutRequest,
  registerRequest,
} from '../services/authService';
import { ROLE_HOME_ROUTES } from '../utils/constants';

export const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [isInitializing, setIsInitializing] = useState(true);

  const restoreSession = useCallback(async () => {
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setIsInitializing(false);
      return;
    }

    try {
      const data = await fetchCurrentUser();
      setUser(data.user || data);
    } catch {
      clearStoredToken();
      setUser(null);
    } finally {
      setIsInitializing(false);
    }
  }, []);

  useEffect(() => {
    restoreSession();
  }, [restoreSession]);

  const login = useCallback(async ({ email, password, rememberMe }) => {
    const data = await loginRequest({ email, password, rememberMe });
    if (data?.token) {
      saveStoredToken(data.token, rememberMe);
    }
    const authenticatedUser = data.user || null;
    setUser(authenticatedUser);
    return authenticatedUser;
  }, []);

  const register = useCallback(async (payload) => {
    const data = await registerRequest(payload);
    return data;
  }, []);

  const logout = useCallback(async () => {
    try {
      await logoutRequest();
    } catch {
      // Clear local session regardless if server cannot be reached
    } finally {
      clearStoredToken();
      setUser(null);
    }
  }, []);

  const getHomeRouteForUser = useCallback((targetUser = user) => {
    if (!targetUser?.role) return '/login';
    return ROLE_HOME_ROUTES[targetUser.role] || '/login';
  }, [user]);

  const value = useMemo(
    () => ({
      user,
      isAuthenticated: Boolean(user),
      isInitializing,
      login,
      register,
      logout,
      refreshUser: restoreSession,
      getHomeRouteForUser,
    }),
    [user, isInitializing, login, register, logout, restoreSession, getHomeRouteForUser]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
