import { EmptyState } from './EmptyState';
import { Spinner } from './LoadingIndicator';

export function Table({
  columns = [],
  data = [],
  rowKey = 'id',
  loading = false,
  emptyTitle = 'No records available',
  emptyDescription = 'Records will appear here once stored in the database.',
}) {
  if (loading) {
    return (
      <div className="table-container" style={{ padding: '40px 20px', textAlign: 'center' }}>
        <Spinner size={24} label="Loading table records..." />
      </div>
    );
  }

  if (!data || data.length === 0) {
    return <EmptyState title={emptyTitle} description={emptyDescription} />;
  }

  return (
    <div className="table-container">
      <table className="data-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col.key}>{col.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.map((row, idx) => (
            <tr key={row[rowKey] ?? idx}>
              {columns.map((col) => (
                <td key={col.key}>
                  {col.render ? col.render(row) : row[col.key] ?? '—'}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
