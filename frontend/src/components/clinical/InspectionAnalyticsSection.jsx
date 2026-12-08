import { BarChart3 } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Card, CardContent, CardDescription, CardHeader, CardTitle, EmptyState } from '../ui';

const CHART_COLORS = ['#0F9D91', '#10243A', '#15803D', '#D97706', '#DC2626', '#61C7E8'];

export function InspectionAnalyticsSection({
  decisions = [],
  categories = [],
  uncertaintyDistribution = [],
  dailyTrends = [],
  extraCards = null,
}) {
  return (
    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: '18px' }}>
      <Card>
        <CardHeader>
          <div>
            <CardTitle>Classification Decision Outcomes</CardTitle>
            <CardDescription>ACCEPT vs. MANUAL REVIEW vs. REJECT-UNKNOWN counts from persisted inspections.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {decisions.length === 0 ? (
            <EmptyState
              icon={BarChart3}
              title="No Predictions Recorded"
              description="Charts populate automatically once specimen images are analyzed."
            />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={decisions} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {decisions.map((entry) => {
                    const color =
                      entry.name === 'ACCEPT'
                        ? '#15803D'
                        : entry.name === 'REJECT-UNKNOWN'
                        ? '#DC2626'
                        : '#D97706';
                    return <Cell key={entry.name} fill={color} />;
                  })}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Biomedical Waste Category Distribution</CardTitle>
            <CardDescription>Mapped WHO streams across classified inspection records.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {categories.length === 0 ? (
            <EmptyState
              icon={BarChart3}
              title="No Category Data"
              description="Accepted or reviewed waste stream assignments appear here."
            />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <PieChart margin={{ top: 14, right: 16, bottom: 8, left: 16 }}>
                <Pie
                  data={categories}
                  dataKey="count"
                  nameKey="name"
                  cx="50%"
                  cy="48%"
                  innerRadius={38}
                  outerRadius={76}
                  paddingAngle={2}
                  label
                >
                  {categories.map((entry, idx) => (
                    <Cell key={entry.name} fill={CHART_COLORS[idx % CHART_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
              </PieChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Uncertainty Score Distribution (MC Dropout MI)</CardTitle>
            <CardDescription>Epistemic mutual information spread across analyzed samples.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {uncertaintyDistribution.every((d) => d.count === 0) ? (
            <EmptyState
              icon={BarChart3}
              title="No Uncertainty Records"
              description="Mutual information buckets render when model inference logs exist."
            />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={uncertaintyDistribution} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip />
                <Bar dataKey="count" fill="#10243A" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div>
            <CardTitle>Inspection Volume Trend</CardTitle>
            <CardDescription>Daily specimen counts grouped directly from backend timestamps.</CardDescription>
          </div>
        </CardHeader>
        <CardContent style={{ height: '290px' }}>
          {dailyTrends.length === 0 ? (
            <EmptyState
              icon={BarChart3}
              title="No Trend History"
              description="Time trends appear once timestamped inspection records exist."
            />
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={dailyTrends} margin={{ top: 10, right: 16, left: 0, bottom: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="date" tick={{ fontSize: 11, fill: '#475569' }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Area
                  type="monotone"
                  dataKey="accepted"
                  name="Accepted"
                  stroke="#15803D"
                  fill="#DCFCE7"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="rejectedOrReview"
                  name="Rejected / Review"
                  stroke="#0F9D91"
                  fill="#DCF4F1"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          )}
        </CardContent>
      </Card>

      {extraCards}
    </div>
  );
}
