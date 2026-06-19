//
// Created by shibo zhao on 2020-09-27.
//

#include "super_odometry/LidarProcess/factor/lidarOptimization.h"

EdgeAnalyticCostFunction::EdgeAnalyticCostFunction(Eigen::Vector3d curr_point_, Eigen::Vector3d last_point_a_, Eigen::Vector3d last_point_b_)
        : curr_point(curr_point_), last_point_a(last_point_a_), last_point_b(last_point_b_){

}

bool EdgeAnalyticCostFunction::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{

    Eigen::Map<const Eigen::Vector3d> t_w_curr(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> q_w_curr(parameters[0]+3);

    Eigen::Vector3d lp;
    lp = q_w_curr * curr_point + t_w_curr; //new point
    Eigen::Vector3d nu = (lp - last_point_a).cross(lp - last_point_b);
    Eigen::Vector3d de = last_point_a - last_point_b;

    residuals[0] = nu.x() / de.norm();
    residuals[1] = nu.y() / de.norm();
    residuals[2] = nu.z() / de.norm();

    if(jacobians != NULL)
    {
        if(jacobians[0] != NULL)
        {
            Eigen::Matrix3d skew_lp = skew(curr_point);
            Eigen::Matrix<double, 3, 6> dp_by_so3;
            (dp_by_so3.block<3,3>(0,0)).setIdentity();
            (dp_by_so3.block<3,3>(0, 3))=-q_w_curr.toRotationMatrix()*skew_lp;
            Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor> > J_se3(jacobians[0]);
            J_se3.setZero();
            Eigen::Vector3d re = last_point_b - last_point_a;
            Eigen::Matrix3d skew_re = skew(re);

            J_se3.block<3,6>(0,0) = skew_re * dp_by_so3/de.norm();
      
        }
    }

    return true;
 
}   


SurfNormAnalyticCostFunction::SurfNormAnalyticCostFunction(Eigen::Vector3d curr_point_, Eigen::Vector3d plane_unit_norm_, double negative_OA_dot_norm_) 
                                                        : curr_point(curr_point_), plane_unit_norm(plane_unit_norm_), negative_OA_dot_norm(negative_OA_dot_norm_) {

}

bool SurfNormAnalyticCostFunction::Evaluate(double const *const *parameters, double *residuals, double **jacobians) const
{
    Eigen::Map<const Eigen::Vector3d> t_w_curr(parameters[0]);
    Eigen::Map<const Eigen::Quaterniond> q_w_curr(parameters[0]+3);
    Eigen::Vector3d point_w = q_w_curr * curr_point + t_w_curr;

    residuals[0] = plane_unit_norm.dot(point_w) + negative_OA_dot_norm;

    if(jacobians != NULL)
    {
        if(jacobians[0] != NULL)
        {

            Eigen::Matrix3d skew_point_w = skew(curr_point);
            Eigen::Matrix<double, 3, 6> dp_by_so3; 
            (dp_by_so3.block<3,3>(0,0)).setIdentity();
            dp_by_so3.block<3,3>(0,3) = -q_w_curr.toRotationMatrix()*skew_point_w;
            Eigen::Map<Eigen::Matrix<double, 1, 7, Eigen::RowMajor> > J_se3(jacobians[0]);
            J_se3.setZero();
            J_se3.block<1,6>(0,0) = plane_unit_norm.transpose() * dp_by_so3;
   
        }
    }
    return true;

}   


bool PoseSE3Parameterization::Plus(const double *x, const double *delta, double *x_plus_delta) const
{
    Eigen::Map<const Eigen::Vector3d> trans(x);

    Eigen::Quaterniond delta_q;
    Eigen::Vector3d delta_t;
    getTransformFromSe3(Eigen::Map<const Eigen::Matrix<double,6,1>>(delta), delta_q, delta_t);
    Eigen::Map<const Eigen::Quaterniond> quater(x+3);
    Eigen::Map<Eigen::Vector3d> trans_plus(x_plus_delta);
    Eigen::Map<Eigen::Quaterniond> quater_plus(x_plus_delta+3);

    quater_plus = delta_q * quater;
    quater_plus.normalized();
    trans_plus = delta_q * trans + delta_t;

    return true;
}


bool PoseSE3Parameterization::PlusJacobian(const double *x, double *jacobian) const
{
    Eigen::Map<Eigen::Matrix<double, 7, 6, Eigen::RowMajor>> j(jacobian);
    (j.topRows(6)).setIdentity();
    (j.bottomRows(1)).setZero();

    return true;
}

// Minus is the inverse of Plus. Plus applies the left-multiplied SE3 increment
// Delta = exp(se3(delta)): q_plus = Delta_q * q, t_plus = Delta_q * t + Delta_t.
// Hence the increment between y and x is Delta = T_y * T_x^{-1}, and
// delta = log(Delta) = [upsilon; omega] in the same [t, rot] ordering used by
// getTransformFromSe3.
bool PoseSE3Parameterization::Minus(const double *y, const double *x, double *y_minus_x) const
{
    Eigen::Map<const Eigen::Vector3d> t_y(y);
    Eigen::Map<const Eigen::Quaterniond> q_y(y + 3);
    Eigen::Map<const Eigen::Vector3d> t_x(x);
    Eigen::Map<const Eigen::Quaterniond> q_x(x + 3);

    // Delta = T_y * T_x^{-1}
    Eigen::Quaterniond dq = (q_y * q_x.conjugate()).normalized();
    if (dq.w() < 0.0) dq.coeffs() *= -1.0;
    Eigen::Vector3d dt = t_y - dq * t_x;

    // omega = log(dq)
    Eigen::AngleAxisd aa(dq);
    double theta = aa.angle();
    Eigen::Vector3d omega = aa.axis() * theta;

    // upsilon = V^{-1} * dt, with V the SO(3) left Jacobian used in
    // getTransformFromSe3 (t = V * upsilon).
    Eigen::Matrix3d Omega = skew(omega);
    Eigen::Matrix3d Vinv;
    if (theta < 1e-10)
    {
        Vinv = Eigen::Matrix3d::Identity() - 0.5 * Omega;
    }
    else
    {
        double half_theta = 0.5 * theta;
        double coeff = (1.0 / (theta * theta)) *
                       (1.0 - (theta * std::cos(half_theta)) / (2.0 * std::sin(half_theta)));
        Vinv = Eigen::Matrix3d::Identity() - 0.5 * Omega + coeff * (Omega * Omega);
    }
    Eigen::Vector3d upsilon = Vinv * dt;

    Eigen::Map<Eigen::Matrix<double, 6, 1>> delta(y_minus_x);
    delta.head<3>() = upsilon;
    delta.tail<3>() = omega;

    return true;
}

bool PoseSE3Parameterization::MinusJacobian(const double *x, double *jacobian) const
{
    Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> j(jacobian);
    j.leftCols<6>().setIdentity();
    j.rightCols<1>().setZero();

    return true;
}


void getTransformFromSe3(const Eigen::Matrix<double,6,1>& se3, Eigen::Quaterniond& q, Eigen::Vector3d& t){
    Eigen::Vector3d omega(se3.data()+3);
    Eigen::Vector3d upsilon(se3.data());
    Eigen::Matrix3d Omega = skew(omega);

    double theta = omega.norm();
    double half_theta = 0.5*theta;

    double imag_factor;
    double real_factor = cos(half_theta);
   
    if(theta<1e-10)
    {
        double theta_sq = theta*theta;
        double theta_po4 = theta_sq*theta_sq;
        imag_factor = 0.5-0.0208333*theta_sq+0.000260417*theta_po4;
    }
    else
    {
        double sin_half_theta = sin(half_theta);
        imag_factor = sin_half_theta/theta;
    }

    q = Eigen::Quaterniond(real_factor, imag_factor*omega.x(), imag_factor*omega.y(), imag_factor*omega.z());


    Eigen::Matrix3d J;
    if (theta<1e-10)
    {
        J = q.matrix();
    }
    else
    {
        Eigen::Matrix3d Omega2 = Omega*Omega;
        J = (Eigen::Matrix3d::Identity() + (1-cos(theta))/(theta*theta)*Omega + (theta-sin(theta))/(pow(theta,3))*Omega2);
    }

    t = J*upsilon;
}

Eigen::Matrix<double,3,3> skew(const Eigen::Matrix<double,3,1>& mat_in){
    Eigen::Matrix<double,3,3> skew_mat;
    skew_mat.setZero();
    skew_mat(0,1) = -mat_in(2);
    skew_mat(0,2) =  mat_in(1);
    skew_mat(1,2) = -mat_in(0);
    skew_mat(1,0) =  mat_in(2);
    skew_mat(2,0) = -mat_in(1);
    skew_mat(2,1) =  mat_in(0);
    return skew_mat;
}
