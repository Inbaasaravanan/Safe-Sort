import { useCallback, useEffect, useState } from 'react';
import { Check, Plus, RefreshCw, Search, ShieldOff, X } from 'lucide-react';
import { useAuth } from '../../hooks/useAuth';
import {
  createAdminUser,
  fetchAdminUsers,
  updateAdminUser,
} from '../../services/adminService';
import { formatDateTime } from '../../utils/formatters';
import {
  validateEmail,
  validateFullName,
  validatePassword,
} from '../../utils/validators';
import {
  Button,
  ConfirmDialog,
  ErrorMessage,
  Modal,
  PasswordField,
  SelectField,
  StatusIndicator,
  Table,
  TextField,
} from '../../components/ui';

const STATUS_VARIANTS = {
  active: 'success',
  pending_approval: 'warning',
  inactive: 'neutral',
  rejected: 'danger',
};

export function AdminUsersPage() {
  const { user: currentUser } = useAuth();
  const [users, setUsers] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');

  const [search, setSearch] = useState('');
  const [roleFilter, setRoleFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');

  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [createForm, setCreateForm] = useState({
    name: '',
    email: '',
    password: '',
    role: 'operator',
    account_status: 'active',
  });
  const [createErrors, setCreateErrors] = useState({});
  const [createSubmitError, setCreateSubmitError] = useState('');
  const [creating, setCreating] = useState(false);

  const [pendingAction, setPendingAction] = useState(null);
  const [updatingAction, setUpdatingAction] = useState(false);

  const loadUsers = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await fetchAdminUsers({
        role: roleFilter || undefined,
        status: statusFilter || undefined,
        search: search.trim() || undefined,
      });
      setUsers(res.users || []);
    } catch (err) {
      setError(err.message || 'Unable to load users.');
    } finally {
      setLoading(false);
    }
  }, [roleFilter, statusFilter, search]);

  useEffect(() => {
    loadUsers();
  }, [loadUsers]);

  async function handleCreateUser(event) {
    event.preventDefault();
    setCreateSubmitError('');

    const errors = {
      name: validateFullName(createForm.name),
      email: validateEmail(createForm.email),
      password: validatePassword(createForm.password, { minLength: 8 }),
    };
    setCreateErrors(errors);
    if (errors.name || errors.email || errors.password) return;

    setCreating(true);
    try {
      const res = await createAdminUser(createForm);
      setFeedback(res.message || 'User created successfully.');
      setCreateModalOpen(false);
      setCreateForm({
        name: '',
        email: '',
        password: '',
        role: 'operator',
        account_status: 'active',
      });
      loadUsers();
    } catch (err) {
      setCreateSubmitError(err.message || 'Failed to create user.');
    } finally {
      setCreating(false);
    }
  }

  async function executeUserUpdate() {
    if (!pendingAction) return;
    setUpdatingAction(true);
    setError('');
    setFeedback('');
    try {
      const res = await updateAdminUser(pendingAction.user.id, pendingAction.payload);
      setFeedback(res.message || 'User updated.');
      setPendingAction(null);
      loadUsers();
    } catch (err) {
      setError(err.message || 'Unable to update user.');
      setPendingAction(null);
    } finally {
      setUpdatingAction(false);
    }
  }

  const columns = [
    { key: 'name', label: 'Name', render: (u) => <strong>{u.name}</strong> },
    { key: 'email', label: 'Email' },
    {
      key: 'role',
      label: 'Role',
      render: (u) => (
        <select
          id={`user-role-${u.id}`}
          name={`user-role-${u.id}`}
          className="form-select"
          style={{ padding: '5px 10px', fontSize: '0.8125rem', minWidth: '130px' }}
          value={u.role}
          disabled={u.id === currentUser?.id}
          aria-label={`Role for ${u.email}`}
          onChange={(e) =>
            setPendingAction({
              user: u,
              payload: { role: e.target.value },
              title: 'Confirm Role Change',
              message: `Change ${u.email} role from '${u.role}' to '${e.target.value}'?`,
            })
          }
        >
          <option value="operator">Operator</option>
          <option value="supervisor">Supervisor</option>
          <option value="admin">Admin</option>
        </select>
      ),
    },
    {
      key: 'account_status',
      label: 'Status',
      render: (u) => (
        <StatusIndicator
          variant={STATUS_VARIANTS[u.account_status] || 'neutral'}
          label={u.account_status}
        />
      ),
    },
    { key: 'created_at', label: 'Created', render: (u) => formatDateTime(u.created_at) },
    {
      key: 'actions',
      label: 'Actions',
      render: (u) => {
        const isSelf = u.id === currentUser?.id;
        return (
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
            {u.account_status === 'pending_approval' && (
              <>
                <Button
                  size="sm"
                  variant="primary"
                  leftIcon={Check}
                  onClick={() =>
                    setPendingAction({
                      user: u,
                      payload: { account_status: 'active' },
                      title: 'Approve Supervisor Account',
                      message: `Approve ${u.email} as an active ${u.role}?`,
                    })
                  }
                >
                  Approve
                </Button>
                <Button
                  size="sm"
                  variant="danger"
                  leftIcon={X}
                  onClick={() =>
                    setPendingAction({
                      user: u,
                      payload: { account_status: 'rejected' },
                      title: 'Reject Supervisor Account',
                      message: `Reject registration request for ${u.email}?`,
                    })
                  }
                >
                  Reject
                </Button>
              </>
            )}

            {u.account_status === 'active' && !isSelf && (
              <Button
                size="sm"
                variant="secondary"
                leftIcon={ShieldOff}
                onClick={() =>
                  setPendingAction({
                    user: u,
                    payload: { account_status: 'inactive' },
                    title: 'Deactivate Account',
                    message: `Deactivate ${u.email}? Their active tokens will be revoked immediately.`,
                  })
                }
              >
                Deactivate
              </Button>
            )}

            {(u.account_status === 'inactive' || u.account_status === 'rejected') && (
              <Button
                size="sm"
                variant="secondary"
                leftIcon={Check}
                onClick={() =>
                  setPendingAction({
                    user: u,
                    payload: { account_status: 'active' },
                    title: 'Activate Account',
                    message: `Re-activate ${u.email}?`,
                  })
                }
              >
                Activate
              </Button>
            )}
          </div>
        );
      },
    },
  ];

  return (
    <div>
      <div className="page-header-row">
        <div>
          <h2 className="page-title">User &amp; Role Management</h2>
          <p className="page-subtitle">
            Approve pending supervisor registrations, provision clinical staff, and enforce access roles.
          </p>
        </div>
        <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
          <Button variant="secondary" size="sm" leftIcon={RefreshCw} onClick={loadUsers}>
            Refresh
          </Button>
          <Button variant="primary" size="sm" leftIcon={Plus} onClick={() => setCreateModalOpen(true)}>
            Create User
          </Button>
        </div>
      </div>

      {error && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="error" message={error} />
        </div>
      )}

      {feedback && (
        <div style={{ marginBottom: '16px' }}>
          <ErrorMessage variant="success" message={feedback} />
        </div>
      )}

      <div className="clinical-toolbar">
        <div style={{ flex: '1 1 220px' }}>
          <TextField
            id="user-search"
            name="userSearch"
            label="Search Name or Email"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search users..."
            icon={Search}
            autoComplete="off"
          />
        </div>
        <div style={{ minWidth: '170px' }}>
          <SelectField
            id="role-filter"
            name="roleFilter"
            label="Role"
            value={roleFilter}
            onChange={(e) => setRoleFilter(e.target.value)}
            options={[
              { value: '', label: 'All Roles' },
              { value: 'operator', label: 'Operator' },
              { value: 'supervisor', label: 'Supervisor' },
              { value: 'admin', label: 'Administrator' },
            ]}
          />
        </div>
        <div style={{ minWidth: '180px' }}>
          <SelectField
            id="status-filter"
            name="statusFilter"
            label="Account Status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            options={[
              { value: '', label: 'All Statuses' },
              { value: 'active', label: 'Active' },
              { value: 'pending_approval', label: 'Pending Approval' },
              { value: 'inactive', label: 'Inactive' },
              { value: 'rejected', label: 'Rejected' },
            ]}
          />
        </div>
      </div>

      <Table
        columns={columns}
        data={users}
        loading={loading}
        emptyTitle="No matching user accounts"
        emptyDescription="Create a user or adjust your search filters."
      />

      <Modal
        isOpen={createModalOpen}
        onClose={() => setCreateModalOpen(false)}
        title="Create User Account"
      >
        {createSubmitError && (
          <div style={{ marginBottom: '14px' }}>
            <ErrorMessage variant="error" message={createSubmitError} />
          </div>
        )}
        <form onSubmit={handleCreateUser} className="auth-form" noValidate>
          <TextField
            id="create-user-name"
            name="name"
            label="Full Name"
            value={createForm.name}
            onChange={(e) => setCreateForm((p) => ({ ...p, name: e.target.value }))}
            autoComplete="name"
            required
            error={createErrors.name}
          />
          <TextField
            id="create-user-email"
            name="email"
            label="Email Address"
            type="email"
            value={createForm.email}
            onChange={(e) => setCreateForm((p) => ({ ...p, email: e.target.value }))}
            autoComplete="email"
            required
            error={createErrors.email}
          />
          <PasswordField
            id="create-user-password"
            name="password"
            label="Temporary Password"
            value={createForm.password}
            onChange={(e) => setCreateForm((p) => ({ ...p, password: e.target.value }))}
            autoComplete="new-password"
            required
            error={createErrors.password}
          />
          <SelectField
            id="create-user-role"
            name="role"
            label="Role"
            value={createForm.role}
            onChange={(e) => setCreateForm((p) => ({ ...p, role: e.target.value }))}
            options={[
              { value: 'operator', label: 'Biomedical Waste Operator' },
              { value: 'supervisor', label: 'Supervisor / Reviewer' },
              { value: 'admin', label: 'Administrator' },
            ]}
          />
          <SelectField
            id="create-user-status"
            name="account_status"
            label="Initial Status"
            value={createForm.account_status}
            onChange={(e) => setCreateForm((p) => ({ ...p, account_status: e.target.value }))}
            options={[
              { value: 'active', label: 'Active' },
              { value: 'pending_approval', label: 'Pending Approval' },
              { value: 'inactive', label: 'Inactive' },
            ]}
          />
          <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px', marginTop: '8px' }}>
            <Button type="button" variant="secondary" onClick={() => setCreateModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" loading={creating}>
              Create User
            </Button>
          </div>
        </form>
      </Modal>

      <ConfirmDialog
        isOpen={Boolean(pendingAction)}
        onClose={() => setPendingAction(null)}
        onConfirm={executeUserUpdate}
        title={pendingAction?.title || 'Confirm User Update'}
        message={pendingAction?.message || ''}
        confirmLabel="Confirm"
        loading={updatingAction}
      />
    </div>
  );
}
