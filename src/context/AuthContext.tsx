import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import {
  onAuthStateChanged,
  signInWithPopup,
  signOut as firebaseSignOut,
  User,
} from 'firebase/auth';
import {
  doc,
  getDoc,
  serverTimestamp,
  updateDoc,
  writeBatch,
} from 'firebase/firestore';
import {
  auth,
  BOOTSTRAPPED_ADMIN_EMAIL,
  db,
  googleProvider,
  handleFirestoreError,
  OperationType,
} from '../lib/firebase';
import { ASPECTS, AspectWeights, UserProfile } from '../types';

export const DEFAULT_WEIGHTS: AspectWeights = {
  'Battery Life': 100,
  Performance: 100,
  'Gaming Capability': 100,
  'Display Quality': 100,
  Portability: 100,
  Durability: 100,
};

export function normalizeAspectWeights(raw?: Record<string, unknown> | null): AspectWeights {
  if (!raw || typeof raw !== 'object') {
    return { ...DEFAULT_WEIGHTS };
  }
  const hasAnyNewKey = ASPECTS.some((asp) => typeof raw[asp] === 'number');
  if (!hasAnyNewKey) {
    return { ...DEFAULT_WEIGHTS };
  }
  const clampWeight = (val: unknown) =>
    typeof val === 'number' && Number.isFinite(val)
      ? Math.min(100, Math.max(0, Math.round(val)))
      : 100;
  return {
    'Battery Life': clampWeight(raw['Battery Life']),
    Performance: clampWeight(raw.Performance),
    'Gaming Capability': clampWeight(raw['Gaming Capability']),
    'Display Quality': clampWeight(raw['Display Quality']),
    Portability: clampWeight(raw.Portability),
    Durability: clampWeight(raw.Durability),
  };
}

interface AuthContextValue {
  user: User | null;
  profile: UserProfile | null;
  isAdmin: boolean;
  authReady: boolean;
  needsRegistration: boolean;
  authModalOpen: boolean;
  setAuthModalOpen: (open: boolean) => void;
  signInWithGoogle: () => Promise<void>;
  completeRegistration: (displayName: string, weights: AspectWeights) => Promise<void>;
  updateProfilePreferences: (displayName: string, weights: AspectWeights) => Promise<void>;
  signOut: () => Promise<void>;
  getIdToken: () => Promise<string | null>;
  authError: string | null;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [isAdmin, setIsAdmin] = useState(false);
  const [authReady, setAuthReady] = useState(false);
  const [needsRegistration, setNeedsRegistration] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, async (firebaseUser) => {
      setUser(firebaseUser);
      setAuthError(null);
      if (!firebaseUser) {
        setProfile(null);
        setIsAdmin(false);
        setNeedsRegistration(false);
        setAuthReady(true);
        return;
      }

      try {
        let adminFlag =
          firebaseUser.emailVerified &&
          firebaseUser.email === BOOTSTRAPPED_ADMIN_EMAIL;

        const userPromise = getDoc(doc(db, 'users', firebaseUser.uid));
        const adminPromise = adminFlag
          ? Promise.resolve(null)
          : getDoc(doc(db, 'admins', firebaseUser.uid));

        const [userRes, adminRes] = await Promise.allSettled([userPromise, adminPromise]);

        if (adminRes.status === 'fulfilled' && adminRes.value?.exists()) {
          adminFlag = true;
        }
        setIsAdmin(adminFlag);

        if (userRes.status === 'fulfilled' && userRes.value.exists()) {
          const data = userRes.value.data() as UserProfile;
          setProfile({
            ...data,
            preferredWeights: normalizeAspectWeights(
              data.preferredWeights as Record<string, unknown> | undefined
            ),
          });
          if (data.role === 'admin') {
            setIsAdmin(true);
          }
          setNeedsRegistration(false);
        } else if (userRes.status === 'fulfilled') {
          setProfile(null);
          setNeedsRegistration(true);
          setAuthModalOpen(true);
        } else {
          console.error('Error loading user profile:', userRes.reason);
        }
      } catch (err) {
        console.error('Error loading user profile:', err);
      } finally {
        setAuthReady(true);
      }
    });

    return () => unsub();
  }, []);

  const signInWithGoogle = useCallback(async () => {
    setAuthError(null);
    try {
      await signInWithPopup(auth, googleProvider);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Sign-in failed';
      setAuthError(msg);
      throw err;
    }
  }, []);

  const completeRegistration = useCallback(
    async (displayName: string, weights: AspectWeights) => {
      if (!user) return;
      const cleanName =
        (displayName.trim() || user.displayName || 'DisTop User')
          .trim()
          .slice(0, 80) || 'DisTop User';
      const cleanPhotoUrl = (user.photoURL || '').slice(0, 500);
      const sanitizedWeights = normalizeAspectWeights(
        weights as Record<string, unknown>
      );
      const isBootAdmin =
        Boolean(user.emailVerified) &&
        user.email?.toLowerCase() === BOOTSTRAPPED_ADMIN_EMAIL.toLowerCase();
      const role: 'user' | 'admin' = isBootAdmin ? 'admin' : 'user';

      const userPath = `users/${user.uid}`;
      const privatePath = `users/${user.uid}/private/info`;

      try {
        const batch = writeBatch(db);
        const payload = {
          uid: user.uid,
          displayName: cleanName,
          photoURL: cleanPhotoUrl,
          role,
          preferredWeights: sanitizedWeights,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        };
        batch.set(doc(db, 'users', user.uid), payload);

        if (user.email) {
          batch.set(doc(db, 'users', user.uid, 'private', 'info'), {
            uid: user.uid,
            email: user.email.trim().slice(0, 254),
            updatedAt: serverTimestamp(),
          });
        }

        await batch.commit();

        setProfile({
          uid: user.uid,
          displayName: cleanName,
          photoURL: cleanPhotoUrl,
          role,
          preferredWeights: sanitizedWeights,
        });
        setIsAdmin(isBootAdmin);
        setNeedsRegistration(false);
        setAuthModalOpen(false);
      } catch (err) {
        handleFirestoreError(err, OperationType.WRITE, `${userPath} / ${privatePath}`);
      }
    },
    [user]
  );

  const updateProfilePreferences = useCallback(
    async (displayName: string, weights: AspectWeights) => {
      if (!user || !profile) return;
      const cleanName = displayName.trim().slice(0, 80) || profile.displayName;
      const sanitizedWeights = normalizeAspectWeights(weights as Record<string, unknown>);
      const path = `users/${user.uid}`;
      try {
        await updateDoc(doc(db, 'users', user.uid), {
          displayName: cleanName,
          preferredWeights: sanitizedWeights,
          updatedAt: serverTimestamp(),
        });
        setProfile({
          ...profile,
          displayName: cleanName,
          preferredWeights: sanitizedWeights,
        });
      } catch (err) {
        handleFirestoreError(err, OperationType.UPDATE, path);
      }
    },
    [user, profile]
  );

  const signOut = useCallback(async () => {
    await firebaseSignOut(auth);
    setProfile(null);
    setIsAdmin(false);
    setNeedsRegistration(false);
  }, []);

  const getIdToken = useCallback(async () => {
    if (!auth.currentUser) return null;
    return await auth.currentUser.getIdToken();
  }, []);

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      profile,
      isAdmin,
      authReady,
      needsRegistration,
      authModalOpen,
      setAuthModalOpen,
      signInWithGoogle,
      completeRegistration,
      updateProfilePreferences,
      signOut,
      getIdToken,
      authError,
    }),
    [
      user,
      profile,
      isAdmin,
      authReady,
      needsRegistration,
      authModalOpen,
      signInWithGoogle,
      completeRegistration,
      updateProfilePreferences,
      signOut,
      getIdToken,
      authError,
    ]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
