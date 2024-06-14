#include <Camera.h>
#include <SLAM.h>

namespace EdgeSLAM {
	int Camera::mnGridSize = 10;
	Camera::Camera(){}
	Camera::~Camera(){}
	Camera::Camera(const cv::Mat& params) {
		mnWidth = (int)params.at<float>(0);
		mnHeight = (int)params.at<float>(1);
		
		fx = params.at<float>(2);
		fy = params.at<float>(3);
		cx = params.at<float>(4);
		cy = params.at<float>(5);

		invfx=1.0 / fx; 
		invfy=(1.0 / fy);

		K = cv::Mat::eye(3, 3, CV_32FC1);
		K.at<float>(0, 0) = fx;
		K.at<float>(1, 1) = fy;
		K.at<float>(0, 2) = cx;
		K.at<float>(1, 2) = cy;
		
		Kinv = cv::Mat::eye(3, 3, CV_32FC1);
		Kinv.at<float>(0, 0) = 1.0 / fx;
		Kinv.at<float>(1, 1) = 1.0 / fy;
		Kinv.at<float>(0, 2) = -cx / fx;
		Kinv.at<float>(1, 2) = -cy / fy;

		Kfluker = (cv::Mat_<float>(3, 3) << fx, 0, 0, 0, fy, 0, -fy * cx, -fx * cy, fx * fy);

		D = cv::Mat::zeros(4, 1, CV_32FC1);
		D.at<float>(0) = params.at<float>(6);
		D.at<float>(1) = params.at<float>(7);
		D.at<float>(2) = params.at<float>(8);
		D.at<float>(3) = params.at<float>(9);
		float _d5 = params.at<float>(10);
		if (_d5 != 0)
		{
			D.resize(5);
			D.at<float>(4) = _d5;
		}
		bDistorted = sqrt(D.dot(D)) > 1e-10;
		u_min = 0.0;
		u_max = (float)mnWidth;
		v_min = 0.0;
		v_max = (float)mnHeight;
		if (bDistorted) {
			undistort_image_bounds();
		}
		mnGridCols = mnWidth / mnGridSize;
		mnGridRows = mnHeight / mnGridSize;

		mfGridElementWidthInv = static_cast<float>(mnGridCols) / (u_max - u_min);
		mfGridElementHeightInv = static_cast<float>(mnGridRows) / (v_max - v_min);

		initUndistortRectifyMap(K, D, cv::Mat(), Knew,   cv::Size(mnWidth, mnHeight), CV_32FC1, map1, map2);

		mCamSensor = (BaseSLAM::CameraSensor)params.at<float>(17);
		mImuSensor= (BaseSLAM::IMUSensor)params.at<float>(18);

		//depth
		mbf = params.at<float>(14);
		mThDepth = params.at<float>(15);
		mDepthMapFactor = params.at<float>(16);
		mb = mbf / fx;

		if (mbf > 10.0) {
			mThDepth = mbf * mThDepth / fx;
			if (fabs(mDepthMapFactor) < 1e-5)
				mDepthMapFactor = 1;
			else
				mDepthMapFactor = 1.0f / mDepthMapFactor;
		}
		std::cout << "test = " << params.at<float>(17) << std::endl;
		if (mCamSensor == BaseSLAM::CameraSensor::MONOCULAR) 
		{
			std::cout <<"Monocular = " << mbf << " " << mThDepth << " " << params.at<float>(15) << " " << fx << " " << mDepthMapFactor << std::endl;
		}

		if (mCamSensor == BaseSLAM::CameraSensor::RGBD)
		{
			std::cout <<"RGBD = " << mbf << " " << mThDepth << " " << params.at<float>(15) << " " << fx << " " << mDepthMapFactor << std::endl;
		}
	}
	Camera::Camera(int _w, int _h, float _fx, float _fy, float _cx, float _cy, float _d1, float _d2, float _d3, float _d4, float _d5)
		:mnWidth(_w), mnHeight(_h), fx(_fx), fy(_fy), cx(_cx), cy(_cy), invfx(1.0/fx), invfy(1.0/fy)
	{
		K = cv::Mat::eye(3, 3, CV_32FC1);
		K.at<float>(0, 0) = fx;
		K.at<float>(1, 1) = fy;
		K.at<float>(0, 2) = cx;
		K.at<float>(1, 2) = cy;

		Kinv = cv::Mat::eye(3, 3, CV_32FC1);
		Kinv.at<float>(0, 0) = 1.0 / fx;
		Kinv.at<float>(1, 1) = 1.0 / fy;
		Kinv.at<float>(0, 2) = -cx / fx;
		Kinv.at<float>(1, 2) = -cy / fy;

		Kfluker = (cv::Mat_<float>(3, 3) << fx, 0, 0, 0, fy, 0, -fy*cx, -fx*cy, fx*fy);

		D = cv::Mat::zeros(4, 1, CV_32FC1);
		D.at<float>(0) = _d1;
		D.at<float>(1) = _d2;
		D.at<float>(2) = _d3;
		D.at<float>(3) = _d4;
		if (_d5 != 0)
		{
			D.resize(5);
			D.at<float>(4) = _d5;
		}

		bDistorted = sqrt(D.dot(D)) > 1e-10;
		u_min = 0.0;
		u_max = (float)mnWidth;
		v_min = 0.0;
		v_max = (float)mnHeight;
		if (bDistorted) {
			undistort_image_bounds();
		}
		mnGridCols = mnWidth / mnGridSize;
		mnGridRows = mnHeight / mnGridSize;

		mfGridElementWidthInv  = static_cast<float>(mnGridCols) / (u_max - u_min);
		mfGridElementHeightInv = static_cast<float>(mnGridRows) / (v_max - v_min);

		initUndistortRectifyMap(K, D, cv::Mat(), Knew, cv::Size(mnWidth, mnHeight), CV_32FC1, map1, map2);
		//cv::getOptimalNewCameraMatrix()

		mCamSensor = BaseSLAM::CameraSensor::MONOCULAR;
	}

	bool Camera::is_in_image(float x, float y, float z) {
		return x > u_min && x < u_max && y > v_min && y < v_max && z > 0.0;
	}
	 
	void Camera::undistort_image_bounds() {
		cv::Mat mat(4, 2, CV_32F);
		mat.at<float>(0, 0) = u_min;		mat.at<float>(0, 1) = v_min;
		mat.at<float>(1, 0) = u_max;		mat.at<float>(1, 1) = v_min;
		mat.at<float>(2, 0) = u_min;		mat.at<float>(2, 1) = v_max;
		mat.at<float>(3, 0) = u_max;		mat.at<float>(3, 1) = v_max;

		// Undistort corners
		std::cout << "K1 = " << K << std::endl;
		mat = mat.reshape(2);
		cv::undistortPoints(mat, mat, K, D, cv::Mat(), K);
		mat = mat.reshape(1);
		std::cout << "K2 = " << K << std::endl;
		u_min = std::min(mat.at<float>(0, 0), mat.at<float>(2, 0));
		u_max = std::max(mat.at<float>(1, 0), mat.at<float>(3, 0));
		v_min = std::min(mat.at<float>(0, 1), mat.at<float>(1, 1));
		v_max = std::max(mat.at<float>(2, 1), mat.at<float>(3, 1));
	}
}