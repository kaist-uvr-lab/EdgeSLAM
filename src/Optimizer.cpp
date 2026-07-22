#include <Optimizer.h>
#include <Frame.h>
#include <KeyFrame.h>
#include <Map.h>
#include <MapPoint.h>
#include <Converter.h>
#include <DataConverter.h>
#include <LoopCloser.h>
#include <ObjectFrame.h>

//#include "g2o/solvers/linear_solver_eigen.h"
//#include "g2o/types/types_six_dof_expmap.h"
//#include "g2o/solvers/linear_solver_dense.h"
//#include "g2o/types/types_seven_dof_expmap.h"

#include <g2o/core/base_edge.h>
#include "g2o/core/base_binary_edge.h"
#include "g2o/solvers/eigen/linear_solver_eigen.h"
#include "g2o/solvers/dense/linear_solver_dense.h"
#include "g2o/core/block_solver.h"
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include "g2o/core/optimization_algorithm_levenberg.h"
#include "g2o/core/robust_kernel_impl.h"

//#include "g2o/types/sba/types_six_dof_expmap.h"
//#include "g2o/types/sim3/types_seven_dof_expmap.h"
//#include <g2o/types/slam3d/vertex_pointxyz.h>

#include <Optimize/VertexPoint.h>
#include <Optimize/VertexFrame.h>
#include <Optimize/EdgeSE3MonoFrame.h>
#include <Optimize/EdgeSE3MonoFramePoint.h>
#include <Optimize/EdgeSE3StereoFrame.h>
#include <Optimize/EdgeSE3StereoFramePoint.h>
#include <Optimize/seven_dof_expmap.h>

namespace EdgeSLAM {

	void Optimizer::GlobalBundleAdjustemnt(Map* pMap, int nIterations, bool* pbStopFlag, const unsigned long nLoopKF, const bool bRobust)
	{
		std::vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
		std::vector<MapPoint*> vpMP = pMap->GetAllMapPoints();
		BundleAdjustment(vpKFs, vpMP, nIterations, pbStopFlag, nLoopKF, bRobust);
	}

	void Optimizer::BundleAdjustment(const std::vector<KeyFrame*>& vpKFs, const std::vector<MapPoint*>& vpMP,
		int nIterations, bool* pbStopFlag, const unsigned long nLoopKF, const bool bRobust)
	{
		std::vector<bool> vbNotIncludedMP;
		vbNotIncludedMP.resize(vpMP.size());

		g2o::SparseOptimizer optimizer;
		//g2o::BlockSolver_6_3::LinearSolverType * linearSolver = linearSolver = new g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>();
		//g2o::BlockSolver_6_3 * solver_ptr = new g2o::BlockSolver_6_3(linearSolver);

		auto linear_solver = std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>();
		auto block_solver = std::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
		auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		optimizer.setAlgorithm(algorithm);

		if (pbStopFlag)
			optimizer.setForceStopFlag(pbStopFlag);

		long unsigned int maxKFid = 0;

		// Set KeyFrame vertices
		for (size_t i = 0; i < vpKFs.size(); i++)
		{
			KeyFrame* pKF = vpKFs[i];
			if (pKF->isBad())
				continue;
			auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pKF->GetPose()));
			vSE3->setId(pKF->mnId);
			vSE3->setFixed(pKF->mnId == pKF->GetMap()->GetInitKFid());
			optimizer.addVertex(vSE3);
			if (pKF->mnId > maxKFid)
				maxKFid = pKF->mnId;
		}

		const float thHuber2D = sqrt(5.99);
		const float thHuber3D = sqrt(7.815);

		// Set MapPoint vertices
		for (size_t i = 0; i < vpMP.size(); i++)
		{
			MapPoint* pMP = vpMP[i];
			if (pMP->isBad())
				continue;
			auto vPoint = new BaseSLAM::Optimization::VertexPoint();
			vPoint->setEstimate(Converter::toVector3d(pMP->GetWorldPos()));
			const int id = pMP->mnId + maxKFid + 1;
			vPoint->setId(id);
			vPoint->setMarginalized(true);
			optimizer.addVertex(vPoint);

			const std::map<KeyFrame*, size_t> observations = pMP->GetObservations();

			int nEdges = 0;
			//SET EDGES
			for (std::map<KeyFrame*, size_t>::const_iterator mit = observations.begin(); mit != observations.end(); mit++)
			{

				KeyFrame* pKF = mit->first;
				if (pKF->isBad() || pKF->mnId > maxKFid)
					continue;

				nEdges++;

				const cv::KeyPoint& kpUn = pKF->mvKeysUn[mit->second];

				if (pKF->mvuRight[mit->second] < 0) {
					Eigen::Matrix<double, 2, 1> obs;
					obs << kpUn.pt.x, kpUn.pt.y;

					auto e = new BaseSLAM::Optimization::EdgeSE3MonoFramePoint();

					e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
					e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));

					e->setMeasurement(obs);
					const float& invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
					e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

					if (bRobust)
					{
						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(thHuber2D);
					}

					e->fx_ = pKF->fx;
					e->fy_ = pKF->fy;
					e->cx_ = pKF->cx;
					e->cy_ = pKF->cy;

					optimizer.addEdge(e);
				}
				else {
					Eigen::Matrix<double, 3, 1> obs;
					obs << kpUn.pt.x, kpUn.pt.y, pKF->mvuRight[mit->second];

					auto e = new BaseSLAM::Optimization::EdgeSE3StereoFramePoint();

					e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
					e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));

					e->setMeasurement(obs);
					const float& invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
					e->setInformation(Eigen::Matrix3d::Identity() * invSigma2);

					if (bRobust)
					{
						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(thHuber3D);
					}

					e->fx_ = pKF->fx;
					e->fy_ = pKF->fy;
					e->cx_ = pKF->cx;
					e->cy_ = pKF->cy;
					e->bf_ = pKF->mbf;
					optimizer.addEdge(e);
				}
			}

			if (nEdges == 0)
			{
				optimizer.removeVertex(vPoint);
				vbNotIncludedMP[i] = true;
			}
			else
			{
				vbNotIncludedMP[i] = false;
			}
		}

		// Optimize!
		optimizer.initializeOptimization();
		optimizer.optimize(nIterations);

		// Recover optimized data

		//Keyframes
		for (size_t i = 0; i < vpKFs.size(); i++)
		{
			KeyFrame* pKF = vpKFs[i];
			if (pKF->isBad())
				continue;
			auto vSE3 = static_cast<BaseSLAM::Optimization::VertexFrame*>(optimizer.vertex(pKF->mnId));
			auto SE3quat = vSE3->estimate();
			if (nLoopKF == 0)
			{
				pKF->SetPose(CommonUtils::DataConverter::toCvMat(SE3quat));
			}
			else
			{
				pKF->mTcwGBA.create(4, 4, CV_32F);
				CommonUtils::DataConverter::toCvMat(SE3quat).copyTo(pKF->mTcwGBA);
				pKF->mnBAGlobalForKF = nLoopKF;
			}
		}

		//Points
		for (size_t i = 0; i < vpMP.size(); i++)
		{
			if (vbNotIncludedMP[i])
				continue;

			MapPoint* pMP = vpMP[i];

			if (pMP->isBad())
				continue;
			auto vPoint = static_cast<BaseSLAM::Optimization::VertexPoint*>(optimizer.vertex(pMP->mnId + maxKFid + 1));

			if (nLoopKF == 0)
			{
				pMP->SetWorldPos(Converter::toCvMat(vPoint->estimate()));
				pMP->UpdateNormalAndDepth();
			}
			else
			{
				pMP->mPosGBA.create(3, 1, CV_32F);
				Converter::toCvMat(vPoint->estimate()).copyTo(pMP->mPosGBA);
				pMP->mnBAGlobalForKF = nLoopKF;
			}
		}

	}

	

	int Optimizer::PoseOptimization(Frame* pFrame)
	{
		g2o::SparseOptimizer optimizer;
		g2o::BlockSolver_6_3::LinearSolverType* linearSolver;

		auto linear_solver = std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>();
		auto block_solver = std::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
		auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		optimizer.setAlgorithm(algorithm);

		int nInitialCorrespondences = 0;

		// Set Frame vertex
		auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
		vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pFrame->GetPose()));
		vSE3->setId(0);
		vSE3->setFixed(false);
		optimizer.addVertex(vSE3);

		// Set MapPoint vertices
		int N = pFrame->N;

		std::vector<BaseSLAM::Optimization::EdgeSE3MonoFrame*> vpEdgesMono;
		std::vector<size_t> vnIndexEdgeMono;
		vpEdgesMono.reserve(N);
		vnIndexEdgeMono.reserve(N);

		std::vector<BaseSLAM::Optimization::EdgeSE3StereoFrame*> vpEdgesStereo;
		std::vector<size_t> vnIndexEdgeStereo;
		vpEdgesStereo.reserve(N);
		vnIndexEdgeStereo.reserve(N);

		float deltaMono = sqrt(5.991);
		const float deltaStereo = sqrt(7.815);
		{
			//std::unique_lock<std::mutex> lock(MapPoint::mGlobalMutex);

			for (int i = 0; i < N; i++)
			{
				MapPoint* pMP = pFrame->mvpMapPoints[i];
				if (pMP)
				{
					////다이나믹 오브젝트는 포함 안함
					//if (pMP->mnObjectID == 1 || pMP->mnObjectID == 57){
					//	pFrame->mvbOutliers[i] = true;
					//	continue;
					//}
					if (pFrame->mvuRight[i] < 0) {
						nInitialCorrespondences++;
						pFrame->mvbOutliers[i] = false;

						Eigen::Matrix<double, 2, 1> obs;
						cv::KeyPoint& kpUn = pFrame->mvKeysUn[i];
						obs << kpUn.pt.x, kpUn.pt.y;

						auto e = new BaseSLAM::Optimization::EdgeSE3MonoFrame();

						e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
						e->setMeasurement(obs);
						float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
						e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(deltaMono);

						e->fx_ = pFrame->fx;
						e->fy_ = pFrame->fy;
						e->cx_ = pFrame->cx;
						e->cy_ = pFrame->cy;
						cv::Mat Xw = pMP->GetWorldPos();
						e->pos_w[0] = Xw.at<float>(0);
						e->pos_w[1] = Xw.at<float>(1);
						e->pos_w[2] = Xw.at<float>(2);

						optimizer.addEdge(e);

						vpEdgesMono.push_back(e);
						vnIndexEdgeMono.push_back(i);
					}
					else {
						nInitialCorrespondences++;
						pFrame->mvbOutliers[i] = false;

						Eigen::Matrix<double, 3, 1> obs;
						cv::KeyPoint& kpUn = pFrame->mvKeysUn[i];
						obs << kpUn.pt.x, kpUn.pt.y, pFrame->mvuRight[i];

						auto e = new BaseSLAM::Optimization::EdgeSE3StereoFrame();

						e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
						e->setMeasurement(obs);
						float invSigma2 = pFrame->mvInvLevelSigma2[kpUn.octave];
						e->setInformation(Eigen::Matrix3d::Identity() * invSigma2);

						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(deltaStereo);

						e->fx_ = pFrame->fx;
						e->fy_ = pFrame->fy;
						e->cx_ = pFrame->cx;
						e->cy_ = pFrame->cy;
						e->bf_ = pFrame->mbf;

						cv::Mat Xw = pMP->GetWorldPos();
						e->pos_w[0] = Xw.at<float>(0);
						e->pos_w[1] = Xw.at<float>(1);
						e->pos_w[2] = Xw.at<float>(2);

						optimizer.addEdge(e);
						vpEdgesStereo.push_back(e);
						vnIndexEdgeStereo.push_back(i);
					}
				}//pMP

			}
		}

		if (nInitialCorrespondences < 3) {
			//delete linearSolver;
			//delete vSE3;
			return 0;
		}
		// We perform 4 optimizations, after each optimization we classify observation as inlier/outlier
		// At the next optimization, outliers are not included, but at the end they can be classified as inliers again.
		float chi2Mono[4] = { 5.991,5.991,5.991,5.991 };
		const float chi2Stereo[4] = { 7.815,7.815,7.815, 7.815 };
		int its[4] = { 10,10,10,10 };

		int nTest = 0;
		int nBad = 0;
		for (size_t it = 0; it < 4; it++)
		{

			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pFrame->GetPose()));
			optimizer.initializeOptimization(0);
			optimizer.optimize(its[it]);

			nBad = 0;
			for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
			{
				auto e = vpEdgesMono[i];

				size_t idx = vnIndexEdgeMono[i];

				if (pFrame->mvbOutliers[idx])
				{
					e->computeError();
				}

				float chi2 = e->chi2();

				if (chi2 > chi2Mono[it])
				{
					pFrame->mvbOutliers[idx] = true;
					e->setLevel(1);
					nBad++;
					if (chi2 < chi2Stereo[it])
						nTest++;
				}
				else
				{
					pFrame->mvbOutliers[idx] = false;
					e->setLevel(0);
				}

				if (it == 2)
					e->setRobustKernel(0);
			}
			for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
			{
				auto e = vpEdgesStereo[i];

				const size_t idx = vnIndexEdgeStereo[i];

				if (pFrame->mvbOutliers[idx])
				{
					e->computeError();
				}

				const float chi2 = e->chi2();

				if (chi2 > chi2Stereo[it])
				{
					pFrame->mvbOutliers[idx] = true;
					e->setLevel(1);
					nBad++;
				}
				else
				{
					e->setLevel(0);
					pFrame->mvbOutliers[idx] = false;
				}

				if (it == 2)
					e->setRobustKernel(0);
			}

			if (optimizer.edges().size() < 10)
				break;
		}

		// Recover optimized pose and return number of inliers
		auto vSE3_recov = static_cast<BaseSLAM::Optimization::VertexFrame*>(optimizer.vertex(0));
		auto SE3quat_recov = vSE3_recov->estimate();
		cv::Mat pose = CommonUtils::DataConverter::toCvMat(SE3quat_recov);
		pFrame->SetPose(pose);
		return nInitialCorrespondences - nBad;
	}

	void Optimizer::LocalBundleAdjustment(KeyFrame* pKF, bool* pbStopFlag, Map* pMap, long long ts)
	{
		// Local KeyFrames: First Breath Search from Current Keyframe
		std::list<KeyFrame*> lLocalKeyFrames;

		lLocalKeyFrames.push_back(pKF);
		pKF->mnBALocalForKF = pKF->mnId;

		const std::vector<KeyFrame*> vNeighKFs = pKF->GetVectorCovisibleKeyFrames();
		for (int i = 0, iend = vNeighKFs.size(); i < iend; i++)
		{
			KeyFrame* pKFi = vNeighKFs[i];
			pKFi->mnBALocalForKF = pKF->mnId;
			if (!pKFi->isBad())
				lLocalKeyFrames.push_back(pKFi);
		}

		// Local MapPoints seen in Local KeyFrames
		std::list<MapPoint*> lLocalMapPoints;
		for (std::list<KeyFrame*>::iterator lit = lLocalKeyFrames.begin(), lend = lLocalKeyFrames.end(); lit != lend; lit++)
		{
			std::vector<MapPoint*> vpMPs = (*lit)->GetMapPointMatches();
			for (std::vector<MapPoint*>::iterator vit = vpMPs.begin(), vend = vpMPs.end(); vit != vend; vit++)
			{
				MapPoint* pMP = *vit;
				if (pMP)
					if (!pMP->isBad()) {
						/*if (pMP->mnObjectID == 1 || pMP->mnObjectID == 57)
							continue;*/
						if (pMP->mnBALocalForKF != pKF->mnId)
						{
							lLocalMapPoints.push_back(pMP);
							pMP->mnBALocalForKF = pKF->mnId;
						}
					}
			}
		}

		// Fixed Keyframes. Keyframes that see Local MapPoints but that are not Local Keyframes
		std::list<KeyFrame*> lFixedCameras;
		for (std::list<MapPoint*>::iterator lit = lLocalMapPoints.begin(), lend = lLocalMapPoints.end(); lit != lend; lit++)
		{
			std::map<KeyFrame*, size_t> observations = (*lit)->GetObservations();
			for (std::map<KeyFrame*, size_t>::iterator mit = observations.begin(), mend = observations.end(); mit != mend; mit++)
			{
				KeyFrame* pKFi = mit->first;

				if (pKFi->mnBALocalForKF != pKF->mnId && pKFi->mnBAFixedForKF != pKF->mnId)
				{
					pKFi->mnBAFixedForKF = pKF->mnId;
					if (!pKFi->isBad())
						lFixedCameras.push_back(pKFi);
				}
			}
		}

		// Setup optimizer
		g2o::SparseOptimizer optimizer;
		auto linear_solver = std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>();
		auto block_solver = std::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
		auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		optimizer.setAlgorithm(algorithm);

		if (pbStopFlag)
			optimizer.setForceStopFlag(pbStopFlag);

		unsigned long maxKFid = 0;

		// Set Local KeyFrame vertices
		for (std::list<KeyFrame*>::iterator lit = lLocalKeyFrames.begin(), lend = lLocalKeyFrames.end(); lit != lend; lit++)
		{
			KeyFrame* pKFi = *lit;
			auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
			vSE3->setId(pKFi->mnId);
			vSE3->setFixed(pKFi->mnId == pKFi->GetMap()->GetInitKFid());
			optimizer.addVertex(vSE3);
			if (pKFi->mnId > maxKFid)
				maxKFid = pKFi->mnId;
		}

		// Set Fixed KeyFrame vertices
		for (std::list<KeyFrame*>::iterator lit = lFixedCameras.begin(), lend = lFixedCameras.end(); lit != lend; lit++)
		{
			KeyFrame* pKFi = *lit;
			auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
			vSE3->setId(pKFi->mnId);
			vSE3->setFixed(true);
			optimizer.addVertex(vSE3);
			if (pKFi->mnId > maxKFid)
				maxKFid = pKFi->mnId;
		}

		// Set MapPoint vertices
		const int nExpectedSize = (lLocalKeyFrames.size() + lFixedCameras.size()) * lLocalMapPoints.size();

		std::vector<BaseSLAM::Optimization::EdgeSE3MonoFramePoint*> vpEdgesMono;
		vpEdgesMono.reserve(nExpectedSize);

		std::vector<KeyFrame*> vpEdgeKFMono;
		vpEdgeKFMono.reserve(nExpectedSize);

		std::vector<MapPoint*> vpMapPointEdgeMono;
		vpMapPointEdgeMono.reserve(nExpectedSize);

		std::vector<BaseSLAM::Optimization::EdgeSE3StereoFramePoint*> vpEdgesStereo;
		vpEdgesStereo.reserve(nExpectedSize);

		std::vector<KeyFrame*> vpEdgeKFStereo;
		vpEdgeKFStereo.reserve(nExpectedSize);

		std::vector<MapPoint*> vpMapPointEdgeStereo;
		vpMapPointEdgeStereo.reserve(nExpectedSize);

		const float thHuberMono = sqrt(5.991);
		const float thHuberStereo = sqrt(7.815);

		for (std::list<MapPoint*>::iterator lit = lLocalMapPoints.begin(), lend = lLocalMapPoints.end(); lit != lend; lit++)
		{
			MapPoint* pMP = *lit;
			auto vPoint = new BaseSLAM::Optimization::VertexPoint();
			vPoint->setEstimate(Converter::toVector3d(pMP->GetWorldPos()));
			int id = pMP->mnId + maxKFid + 1;
			vPoint->setId(id);
			vPoint->setMarginalized(true);
			optimizer.addVertex(vPoint);

			const std::map<KeyFrame*, size_t> observations = pMP->GetObservations();

			//Set edges
			for (std::map<KeyFrame*, size_t>::const_iterator mit = observations.begin(), mend = observations.end(); mit != mend; mit++)
			{
				KeyFrame* pKFi = mit->first;

				if (!pKFi->isBad())
				{
					const cv::KeyPoint& kpUn = pKFi->mvKeysUn[mit->second];

					if (pKFi->mvuRight[mit->second] < 0) {
						Eigen::Matrix<double, 2, 1> obs;
						obs << kpUn.pt.x, kpUn.pt.y;

						auto e = new BaseSLAM::Optimization::EdgeSE3MonoFramePoint();

						e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
						e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));

						e->setMeasurement(obs);
						const float& invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
						e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(thHuberMono);

						e->fx_ = pKFi->fx;
						e->fy_ = pKFi->fy;
						e->cx_ = pKFi->cx;
						e->cy_ = pKFi->cy;

						optimizer.addEdge(e);
						vpEdgesMono.push_back(e);
						vpEdgeKFMono.push_back(pKFi);
						vpMapPointEdgeMono.push_back(pMP);
					}
					else {
						Eigen::Matrix<double, 3, 1> obs;
						obs << kpUn.pt.x, kpUn.pt.y, pKFi->mvuRight[mit->second];

						auto e = new BaseSLAM::Optimization::EdgeSE3StereoFramePoint();

						e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFi->mnId)));
						e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));

						e->setMeasurement(obs);
						const float& invSigma2 = pKFi->mvInvLevelSigma2[kpUn.octave];
						e->setInformation(Eigen::Matrix3d::Identity() * invSigma2);

						g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber();
						e->setRobustKernel(rk);
						rk->setDelta(thHuberStereo);

						e->fx_ = pKFi->fx;
						e->fy_ = pKFi->fy;
						e->cx_ = pKFi->cx;
						e->cy_ = pKFi->cy;
						e->bf_ = pKFi->mbf;

						optimizer.addEdge(e);
						vpEdgesStereo.push_back(e);
						vpEdgeKFStereo.push_back(pKFi);
						vpMapPointEdgeStereo.push_back(pMP);
					}
				}
			}
		}

		if (pbStopFlag)
			if (*pbStopFlag)
				return;

		optimizer.initializeOptimization();
		optimizer.optimize(5);

		bool bDoMore = true;

		if (pbStopFlag)
			if (*pbStopFlag)
				bDoMore = false;

		if (bDoMore)
		{

			// Check inlier observations
			for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
			{
				auto e = vpEdgesMono[i];
				MapPoint* pMP = vpMapPointEdgeMono[i];

				if (pMP->isBad())
					continue;

				if (e->chi2() > 5.991 || !e->isDepthPositive())
				{
					e->setLevel(1);
				}

				e->setRobustKernel(0);
			}
			for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
			{
				auto e = vpEdgesStereo[i];
				MapPoint* pMP = vpMapPointEdgeStereo[i];

				if (pMP->isBad())
					continue;

				if (e->chi2() > 7.815 || !e->isDepthPositive())
				{
					e->setLevel(1);
				}

				e->setRobustKernel(0);
			}
			// Optimize again without the outliers
			optimizer.initializeOptimization(0);
			optimizer.optimize(10);

		}

		std::vector<std::pair<KeyFrame*, MapPoint*> > vToErase;
		vToErase.reserve(vpEdgesMono.size());

		// Check inlier observations       
		for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
		{
			auto e = vpEdgesMono[i];
			MapPoint* pMP = vpMapPointEdgeMono[i];

			if (pMP->isBad())
				continue;

			if (e->chi2() > 5.991 || !e->isDepthPositive())
			{
				KeyFrame* pKFi = vpEdgeKFMono[i];
				vToErase.push_back(std::make_pair(pKFi, pMP));
			}
		}
		for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
		{
			auto e = vpEdgesStereo[i];
			MapPoint* pMP = vpMapPointEdgeStereo[i];

			if (pMP->isBad())
				continue;

			if (e->chi2() > 7.815 || !e->isDepthPositive())
			{
				KeyFrame* pKFi = vpEdgeKFStereo[i];
				vToErase.push_back(std::make_pair(pKFi, pMP));
			}
		}

		// Get Map Mutex
		std::unique_lock<std::mutex> lock(pMap->mMutexMapUpdate);

		if (!vToErase.empty())
		{
			for (size_t i = 0; i < vToErase.size(); i++)
			{
				KeyFrame* pKFi = vToErase[i].first;
				MapPoint* pMPi = vToErase[i].second;
				pKFi->EraseMapPointMatch(pMPi);
				pMPi->EraseObservation(pKFi);
			}
		}

		// Recover optimized data

		//Keyframes
		for (std::list<KeyFrame*>::iterator lit = lLocalKeyFrames.begin(), lend = lLocalKeyFrames.end(); lit != lend; lit++)
		{
			KeyFrame* pKF = *lit;
			auto vSE3 = static_cast<BaseSLAM::Optimization::VertexFrame*>(optimizer.vertex(pKF->mnId));
			auto SE3quat = vSE3->estimate();
			pKF->SetPose(CommonUtils::DataConverter::toCvMat(SE3quat));
		}

		//Points
		for (std::list<MapPoint*>::iterator lit = lLocalMapPoints.begin(), lend = lLocalMapPoints.end(); lit != lend; lit++)
		{
			MapPoint* pMP = *lit;
			auto vPoint = static_cast<BaseSLAM::Optimization::VertexPoint*>(optimizer.vertex(pMP->mnId + maxKFid + 1));
			pMP->SetWorldPos(Converter::toCvMat(vPoint->estimate()));
			pMP->UpdateNormalAndDepth();
			pMP->mnLastUpdatedTime = ts;
		}
	}

	void Optimizer::LocalBundleAdjustment(KeyFrame* pMainKF, std::vector<KeyFrame*> vpAdjustKF, std::vector<KeyFrame*> vpFixedKF, bool* pbStopFlag, long long ts) {
		bool bShowImages = false;

		std::vector<MapPoint*> vpMPs;

		g2o::SparseOptimizer optimizer;
		auto linear_solver = std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>();
		auto block_solver = std::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
		auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		optimizer.setAlgorithm(algorithm);
		optimizer.setVerbose(false);

		if (pbStopFlag)
			optimizer.setForceStopFlag(pbStopFlag);

		long unsigned int maxKFid = 0;
		std::set<KeyFrame*> spKeyFrameBA;

		Map* pCurrentMap = pMainKF->GetMap();

		// Set fixed KeyFrame vertices
		int numInsertedPoints = 0;
		for (KeyFrame* pKFi : vpFixedKF)
		{
			if (pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
			{
				continue;
			}

			pKFi->mnBALocalForMerge = pMainKF->mnId;

			auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
			vSE3->setId(pKFi->mnId);
			vSE3->setFixed(true);
			optimizer.addVertex(vSE3);
			if (pKFi->mnId > maxKFid)
				maxKFid = pKFi->mnId;

			std:: set<MapPoint*> spViewMPs = pKFi->GetMapPoints();
			for (MapPoint* pMPi : spViewMPs)
			{
				if (pMPi)
					if (!pMPi->isBad() && pMPi->GetMap() == pCurrentMap)

						if (pMPi->mnBALocalForMerge != pMainKF->mnId)
						{
							vpMPs.push_back(pMPi);
							pMPi->mnBALocalForMerge = pMainKF->mnId;
							numInsertedPoints++;
						}
			}

			spKeyFrameBA.insert(pKFi);
		}

		// Set non fixed Keyframe vertices
		std::set<KeyFrame*> spAdjustKF(vpAdjustKF.begin(), vpAdjustKF.end());
		numInsertedPoints = 0;
		for (KeyFrame* pKFi : vpAdjustKF)
		{
			if (pKFi->isBad() || pKFi->GetMap() != pCurrentMap)
				continue;

			pKFi->mnBALocalForMerge = pMainKF->mnId;

			auto vSE3 = new BaseSLAM::Optimization::VertexFrame();
			vSE3->setEstimate(CommonUtils::DataConverter::toSE3Quat(pKFi->GetPose()));
			vSE3->setId(pKFi->mnId);
			optimizer.addVertex(vSE3);
			if (pKFi->mnId > maxKFid)
				maxKFid = pKFi->mnId;

			std::set<MapPoint*> spViewMPs = pKFi->GetMapPoints();
			for (MapPoint* pMPi : spViewMPs)
			{
				if (pMPi)
				{
					if (!pMPi->isBad() && pMPi->GetMap() == pCurrentMap)
					{
						if (pMPi->mnBALocalForMerge != pMainKF->mnId)
						{
							vpMPs.push_back(pMPi);
							pMPi->mnBALocalForMerge = pMainKF->mnId;
							numInsertedPoints++;
						}
					}
				}
			}

			spKeyFrameBA.insert(pKFi);
		}

		// Set MapPoint vertices
		const int nExpectedSize = (vpAdjustKF.size() + vpFixedKF.size()) * vpMPs.size();

		std::vector<BaseSLAM::Optimization::EdgeSE3MonoFramePoint*> vpEdgesMono;
		vpEdgesMono.reserve(nExpectedSize);

		std::vector<KeyFrame*> vpEdgeKFMono;
		vpEdgeKFMono.reserve(nExpectedSize);

		std::vector<MapPoint*> vpMapPointEdgeMono;
		vpMapPointEdgeMono.reserve(nExpectedSize);

		std::vector<BaseSLAM::Optimization::EdgeSE3StereoFramePoint*> vpEdgesStereo;
		vpEdgesStereo.reserve(nExpectedSize);

		std::vector<KeyFrame*> vpEdgeKFStereo;
		vpEdgeKFStereo.reserve(nExpectedSize);

		std::vector<MapPoint*> vpMapPointEdgeStereo;
		vpMapPointEdgeStereo.reserve(nExpectedSize);

		const float thHuber2D = sqrt(5.99);
		const float thHuber3D = sqrt(7.815);

		// Set MapPoint vertices
		std::map<KeyFrame*, int> mpObsKFs;
		std::map<KeyFrame*, int> mpObsFinalKFs;
		std::map<MapPoint*, int> mpObsMPs;
		for (unsigned int i = 0; i < vpMPs.size(); ++i)
		{
			MapPoint* pMPi = vpMPs[i];
			if (pMPi->isBad())
				continue;
			auto vPoint = new BaseSLAM::Optimization::VertexPoint();
			vPoint->setEstimate(Converter::toVector3d(pMPi->GetWorldPos()));
			const int id = pMPi->mnId + maxKFid + 1;
			vPoint->setId(id);
			vPoint->setMarginalized(true);
			optimizer.addVertex(vPoint);

			const auto observations = pMPi->GetObservations();
			int nEdges = 0;
			//SET EDGES
			for (std::map<KeyFrame*, size_t>::const_iterator mit = observations.begin(); mit != observations.end(); mit++)
			{
				KeyFrame* pKF = mit->first;
				if (pKF->isBad() || pKF->mnId > maxKFid || pKF->mnBALocalForMerge != pMainKF->mnId || !pKF->GetMapPoint(mit->second))
					continue;

				nEdges++;

				const cv::KeyPoint& kpUn = pKF->mvKeysUn[mit->second];

				if (pKF->mvuRight[mit->second] < 0) //Monocular
				{
					mpObsMPs[pMPi]++;
					Eigen::Matrix<double, 2, 1> obs;
					obs << kpUn.pt.x, kpUn.pt.y;

					auto e = new BaseSLAM::Optimization::EdgeSE3MonoFramePoint();

					e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
					e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
					e->setMeasurement(obs);
					const float& invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
					e->setInformation(Eigen::Matrix2d::Identity() * invSigma2);

					g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
					e->setRobustKernel(rk);
					rk->setDelta(thHuber2D);

					//e->pCamera = pKF->mpCamera;

					optimizer.addEdge(e);

					vpEdgesMono.push_back(e);
					vpEdgeKFMono.push_back(pKF);
					vpMapPointEdgeMono.push_back(pMPi);

					mpObsKFs[pKF]++;
				}
				else // RGBD or Stereo
				{
					mpObsMPs[pMPi] += 2;
					Eigen::Matrix<double, 3, 1> obs;
					const float kp_ur = pKF->mvuRight[mit->second];
					obs << kpUn.pt.x, kpUn.pt.y, kp_ur;

					auto e = new BaseSLAM::Optimization::EdgeSE3StereoFramePoint();

					e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKF->mnId)));
					e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id)));
					e->setMeasurement(obs);
					const float& invSigma2 = pKF->mvInvLevelSigma2[kpUn.octave];
					Eigen::Matrix3d Info = Eigen::Matrix3d::Identity() * invSigma2;
					e->setInformation(Info);

					g2o::RobustKernelHuber* rk = new g2o::RobustKernelHuber;
					e->setRobustKernel(rk);
					rk->setDelta(thHuber3D);

					e->fx_ = pKF->fx;
					e->fy_ = pKF->fy;
					e->cx_ = pKF->cx;
					e->cy_ = pKF->cy;
					e->bf_ = pKF->mbf;

					optimizer.addEdge(e);

					vpEdgesStereo.push_back(e);
					vpEdgeKFStereo.push_back(pKF);
					vpMapPointEdgeStereo.push_back(pMPi);

					mpObsKFs[pKF]++;
				}
			}
		}

		if (pbStopFlag)
			if (*pbStopFlag)
				return;

		optimizer.initializeOptimization();
		optimizer.optimize(5);

		bool bDoMore = true;

		if (pbStopFlag)
			if (*pbStopFlag)
				bDoMore = false;

		std::map<unsigned long int, int> mWrongObsKF;
		if (bDoMore)
		{
			// Check inlier observations
			int badMonoMP = 0, badStereoMP = 0;
			for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
			{
				auto e = vpEdgesMono[i];
				MapPoint* pMP = vpMapPointEdgeMono[i];

				if (pMP->isBad())
					continue;

				if (e->chi2() > 5.991 || !e->isDepthPositive())
				{
					e->setLevel(1);
					badMonoMP++;
				}
				e->setRobustKernel(0);
			}

			for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
			{
				auto e = vpEdgesStereo[i];
				MapPoint* pMP = vpMapPointEdgeStereo[i];

				if (pMP->isBad())
					continue;

				if (e->chi2() > 7.815 || !e->isDepthPositive())
				{
					e->setLevel(1);
					badStereoMP++;
				}

				e->setRobustKernel(0);
			}
			optimizer.initializeOptimization(0);
			optimizer.optimize(10);
		}

		std::vector<std::pair<KeyFrame*, MapPoint*> > vToErase;
		vToErase.reserve(vpEdgesMono.size() + vpEdgesStereo.size());
		std::set<MapPoint*> spErasedMPs;
		std::set<KeyFrame*> spErasedKFs;

		// Check inlier observations
		int badMonoMP = 0, badStereoMP = 0;
		for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
		{
			auto e = vpEdgesMono[i];
			MapPoint* pMP = vpMapPointEdgeMono[i];

			if (pMP->isBad())
				continue;

			if (e->chi2() > 5.991 || !e->isDepthPositive())
			{
				KeyFrame* pKFi = vpEdgeKFMono[i];
				vToErase.push_back(std::make_pair(pKFi, pMP));
				mWrongObsKF[pKFi->mnId]++;
				badMonoMP++;

				spErasedMPs.insert(pMP);
				spErasedKFs.insert(pKFi);
			}
		}

		for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
		{
			auto e = vpEdgesStereo[i];
			MapPoint* pMP = vpMapPointEdgeStereo[i];

			if (pMP->isBad())
				continue;

			if (e->chi2() > 7.815 || !e->isDepthPositive())
			{
				KeyFrame* pKFi = vpEdgeKFStereo[i];
				vToErase.push_back(std::make_pair(pKFi, pMP));
				mWrongObsKF[pKFi->mnId]++;
				badStereoMP++;

				spErasedMPs.insert(pMP);
				spErasedKFs.insert(pKFi);
			}
		}

		// Get Map Mutex
		std::unique_lock<std::mutex> lock(pMainKF->GetMap()->mMutexMapUpdate);

		if (!vToErase.empty())
		{
			for (size_t i = 0; i < vToErase.size(); i++)
			{
				KeyFrame* pKFi = vToErase[i].first;
				MapPoint* pMPi = vToErase[i].second;
				pKFi->EraseMapPointMatch(pMPi);
				pMPi->EraseObservation(pKFi);
			}
		}
		for (unsigned int i = 0; i < vpMPs.size(); ++i)
		{
			MapPoint* pMPi = vpMPs[i];
			if (pMPi->isBad())
				continue;

			const std::map<KeyFrame*, size_t> observations = pMPi->GetObservations();
			for (std::map<KeyFrame*, size_t>::const_iterator mit = observations.begin(); mit != observations.end(); mit++)
			{
				KeyFrame* pKF = mit->first;
				if (pKF->isBad() || pKF->mnId > maxKFid || pKF->mnBALocalForKF != pMainKF->mnId || !pKF->GetMapPoint(mit->second))
					continue;

				if (pKF->mvuRight[mit->second] < 0) //Monocular
				{
					mpObsFinalKFs[pKF]++;
				}
				else // RGBD or Stereo
				{
					mpObsFinalKFs[pKF]++;
				}
			}
		}

		// Recover optimized data
		// Keyframes
		for (KeyFrame* pKFi : vpAdjustKF)
		{
			if (pKFi->isBad())
				continue;

			auto vSE3 = static_cast<BaseSLAM::Optimization::VertexFrame*>(optimizer.vertex(pKFi->mnId));
			auto SE3quat = vSE3->estimate();
			cv::Mat Tiw = CommonUtils::DataConverter::toCvMat(SE3quat);
			
			int numMonoBadPoints = 0, numMonoOptPoints = 0;
			int numStereoBadPoints = 0, numStereoOptPoints = 0;
			std::vector<MapPoint*> vpMonoMPsOpt, vpStereoMPsOpt;
			std::vector<MapPoint*> vpMonoMPsBad, vpStereoMPsBad;

			for (size_t i = 0, iend = vpEdgesMono.size(); i < iend; i++)
			{
				auto e = vpEdgesMono[i];
				MapPoint* pMP = vpMapPointEdgeMono[i];
				KeyFrame* pKFedge = vpEdgeKFMono[i];

				if (pKFi != pKFedge)
				{
					continue;
				}

				if (pMP->isBad())
					continue;

				if (e->chi2() > 5.991 || !e->isDepthPositive())
				{
					numMonoBadPoints++;
					vpMonoMPsBad.push_back(pMP);

				}
				else
				{
					numMonoOptPoints++;
					vpMonoMPsOpt.push_back(pMP);
				}

			}

			for (size_t i = 0, iend = vpEdgesStereo.size(); i < iend; i++)
			{
				auto e = vpEdgesStereo[i];
				MapPoint* pMP = vpMapPointEdgeStereo[i];
				KeyFrame* pKFedge = vpEdgeKFMono[i];

				if (pKFi != pKFedge)
				{
					continue;
				}

				if (pMP->isBad())
					continue;

				if (e->chi2() > 7.815 || !e->isDepthPositive())
				{
					numStereoBadPoints++;
					vpStereoMPsBad.push_back(pMP);
				}
				else
				{
					numStereoOptPoints++;
					vpStereoMPsOpt.push_back(pMP);
				}
			}

			pKFi->SetPose(Tiw);
		}

		//Points
		for (MapPoint* pMPi : vpMPs)
		{
			if (pMPi->isBad())
				continue;

			auto vPoint = static_cast<BaseSLAM::Optimization::VertexPoint*>(optimizer.vertex(pMPi->mnId + maxKFid + 1));
			pMPi->SetWorldPos(Converter::toCvMat(vPoint->estimate()));
			pMPi->UpdateNormalAndDepth();
			pMPi->mnLastUpdatedTime = ts;
		}
	}

	void Optimizer::OptimizeEssentialGraph(Map* pMap, KeyFrame* pLoopKF, KeyFrame* pCurKF,
		const KeyFrameAndPose &NonCorrectedSim3,
		const KeyFrameAndPose &CorrectedSim3,
		const std::map<KeyFrame *, std::set<KeyFrame *> > &LoopConnections, const bool &bFixScale)
	{
		// Setup optimizer
		g2o::SparseOptimizer optimizer;
		optimizer.setVerbose(false);
		auto linear_solver = std::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_7_3::PoseMatrixType>>();
		auto block_solver = std::make_unique<g2o::BlockSolver_7_3>(std::move(linear_solver));
		auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		algorithm->setUserLambdaInit(1e-16);
		optimizer.setAlgorithm(algorithm);

		const std::vector<KeyFrame*> vpKFs = pMap->GetAllKeyFrames();
		const std::vector<MapPoint*> vpMPs = pMap->GetAllMapPoints();

		const int nMaxKFid = pMap->GetMaxKFid();

		std::vector<BaseSLAM::Optimization::Sim3, Eigen::aligned_allocator<BaseSLAM::Optimization::Sim3> > vScw(nMaxKFid + 1);
		std::vector<BaseSLAM::Optimization::Sim3, Eigen::aligned_allocator<BaseSLAM::Optimization::Sim3> > vCorrectedSwc(nMaxKFid + 1);
		std::vector<BaseSLAM::Optimization::VertexSim3Expmap*> vpVertices(nMaxKFid + 1);

		const int minFeat = 100;

		// Set KeyFrame vertices
		for (size_t i = 0, iend = vpKFs.size(); i<iend; i++)
		{
			KeyFrame* pKF = vpKFs[i];
			if (pKF->isBad())
				continue;
			auto VSim3 = new BaseSLAM::Optimization::VertexSim3Expmap();

			const int nIDi = pKF->mnId;

			KeyFrameAndPose::const_iterator it = CorrectedSim3.find(pKF);

			if (it != CorrectedSim3.end())
			{
				vScw[nIDi] = it->second;
				VSim3->setEstimate(it->second);
			}
			else
			{
				Eigen::Matrix<double, 3, 3> Rcw = Converter::toMatrix3d(pKF->GetRotation());
				Eigen::Matrix<double, 3, 1> tcw = Converter::toVector3d(pKF->GetTranslation());
				BaseSLAM::Optimization::Sim3 Siw(Rcw, tcw, 1.0);
				vScw[nIDi] = Siw;
				VSim3->setEstimate(Siw);
			}

			if (pKF->mnId == pMap->GetInitKFid())
				VSim3->setFixed(true);

			VSim3->setId(nIDi);
			VSim3->setMarginalized(false);
			VSim3->_fix_scale = bFixScale;

			optimizer.addVertex(VSim3);

			vpVertices[nIDi] = VSim3;
		}


		std::set<std::pair<long unsigned int, long unsigned int> > sInsertedEdges;

		const Eigen::Matrix<double, 7, 7> matLambda = Eigen::Matrix<double, 7, 7>::Identity();

		// Set Loop edges
		for (std::map<KeyFrame *, std::set<KeyFrame *> >::const_iterator mit = LoopConnections.begin(), mend = LoopConnections.end(); mit != mend; mit++)
		{
			KeyFrame* pKF = mit->first;
			const long unsigned int nIDi = pKF->mnId;
			const std::set<KeyFrame*> &spConnections = mit->second;
			const BaseSLAM::Optimization::Sim3 Siw = vScw[nIDi];
			const BaseSLAM::Optimization::Sim3 Swi = Siw.inverse();

			for (std::set<KeyFrame*>::const_iterator sit = spConnections.begin(), send = spConnections.end(); sit != send; sit++)
			{
				const long unsigned int nIDj = (*sit)->mnId;
				if ((nIDi != pCurKF->mnId || nIDj != pLoopKF->mnId) && pKF->GetWeight(*sit)<minFeat)
					continue;

				const BaseSLAM::Optimization::Sim3 Sjw = vScw[nIDj];
				const BaseSLAM::Optimization::Sim3 Sji = Sjw * Swi;

				auto e = new BaseSLAM::Optimization::EdgeSim3();
				e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
				e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
				e->setMeasurement(Sji);

				e->information() = matLambda;

				optimizer.addEdge(e);

				sInsertedEdges.insert(std::make_pair(std::min(nIDi, nIDj), std::max(nIDi, nIDj)));
			}
		}

		// Set normal edges
		for (size_t i = 0, iend = vpKFs.size(); i<iend; i++)
		{
			KeyFrame* pKF = vpKFs[i];

			const int nIDi = pKF->mnId;

			BaseSLAM::Optimization::Sim3 Swi;

			KeyFrameAndPose::const_iterator iti = NonCorrectedSim3.find(pKF);

			if (iti != NonCorrectedSim3.end())
				Swi = (iti->second).inverse();
			else
				Swi = vScw[nIDi].inverse();

			KeyFrame* pParentKF = pKF->GetParent();

			// Spanning tree edge
			if (pParentKF)
			{
				int nIDj = pParentKF->mnId;

				BaseSLAM::Optimization::Sim3 Sjw;

				KeyFrameAndPose::const_iterator itj = NonCorrectedSim3.find(pParentKF);

				if (itj != NonCorrectedSim3.end())
					Sjw = itj->second;
				else
					Sjw = vScw[nIDj];

				BaseSLAM::Optimization::Sim3 Sji = Sjw * Swi;

				auto e = new BaseSLAM::Optimization::EdgeSim3();
				e->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDj)));
				e->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
				e->setMeasurement(Sji);

				e->information() = matLambda;
				optimizer.addEdge(e);
			}

			// Loop edges
			const std::set<KeyFrame*> sLoopEdges = pKF->GetLoopEdges();
			for (std::set<KeyFrame*>::const_iterator sit = sLoopEdges.begin(), send = sLoopEdges.end(); sit != send; sit++)
			{
				KeyFrame* pLKF = *sit;
				if (pLKF->mnId<pKF->mnId)
				{
					BaseSLAM::Optimization::Sim3 Slw;

					KeyFrameAndPose::const_iterator itl = NonCorrectedSim3.find(pLKF);

					if (itl != NonCorrectedSim3.end())
						Slw = itl->second;
					else
						Slw = vScw[pLKF->mnId];

					BaseSLAM::Optimization::Sim3 Sli = Slw * Swi;
					auto el = new BaseSLAM::Optimization::EdgeSim3();
					el->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pLKF->mnId)));
					el->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
					el->setMeasurement(Sli);
					el->information() = matLambda;
					optimizer.addEdge(el);
				}
			}

			// Covisibility graph edges
			const std::vector<KeyFrame*> vpConnectedKFs = pKF->GetCovisiblesByWeight(minFeat);
			for (std::vector<KeyFrame*>::const_iterator vit = vpConnectedKFs.begin(); vit != vpConnectedKFs.end(); vit++)
			{
				KeyFrame* pKFn = *vit;
				if (pKFn && pKFn != pParentKF && !pKF->hasChild(pKFn) && !sLoopEdges.count(pKFn))
				{
					if (!pKFn->isBad() && pKFn->mnId<pKF->mnId)
					{
						if (sInsertedEdges.count(std::make_pair(std::min(pKF->mnId, pKFn->mnId), std::max(pKF->mnId, pKFn->mnId))))
							continue;

						BaseSLAM::Optimization::Sim3 Snw;

						KeyFrameAndPose::const_iterator itn = NonCorrectedSim3.find(pKFn);

						if (itn != NonCorrectedSim3.end())
							Snw = itn->second;
						else
							Snw = vScw[pKFn->mnId];

						BaseSLAM::Optimization::Sim3 Sni = Snw * Swi;

						auto en = new BaseSLAM::Optimization::EdgeSim3();
						en->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(pKFn->mnId)));
						en->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(nIDi)));
						en->setMeasurement(Sni);
						en->information() = matLambda;
						optimizer.addEdge(en);
					}
				}
			}
		}

		// Optimize!
		optimizer.initializeOptimization();
		optimizer.optimize(20);

		std::unique_lock<std::mutex> lock(pMap->mMutexMapUpdate);

		// SE3 Pose Recovering. Sim3:[sR t;0 1] -> SE3:[R t/s;0 1]
		for (size_t i = 0; i<vpKFs.size(); i++)
		{
			KeyFrame* pKFi = vpKFs[i];

			const int nIDi = pKFi->mnId;

			auto VSim3 = static_cast<BaseSLAM::Optimization::VertexSim3Expmap*>(optimizer.vertex(nIDi));
			BaseSLAM::Optimization::Sim3 CorrectedSiw = VSim3->estimate();
			vCorrectedSwc[nIDi] = CorrectedSiw.inverse();
			Eigen::Matrix3d eigR = CorrectedSiw.rotation().toRotationMatrix();
			Eigen::Vector3d eigt = CorrectedSiw.translation();
			double s = CorrectedSiw.scale();

			eigt *= (1. / s); //[R t/s;0 1]

			cv::Mat Tiw = Converter::toCvSE3(eigR, eigt);

			pKFi->SetPose(Tiw);
		}

		// Correct points. Transform to "non-optimized" reference keyframe pose and transform back with optimized pose
		for (size_t i = 0, iend = vpMPs.size(); i<iend; i++)
		{
			MapPoint* pMP = vpMPs[i];

			if (!pMP || pMP->isBad())
				continue;

			int nIDr;
			if (pMP->mnCorrectedByKF == pCurKF->mnId)
			{
				nIDr = pMP->mnCorrectedReference;
			}
			else
			{
				KeyFrame* pRefKF = pMP->GetReferenceKeyFrame();
				if (!pRefKF || pRefKF->isBad())
					std::cout << "OptimizeEssentialGraph::MP::GetReferenceFrame" << std::endl;
				nIDr = pRefKF->mnId;
			}


			BaseSLAM::Optimization::Sim3 Srw = vScw[nIDr];
			BaseSLAM::Optimization::Sim3 correctedSwr = vCorrectedSwc[nIDr];

			cv::Mat P3Dw = pMP->GetWorldPos();
			Eigen::Matrix<double, 3, 1> eigP3Dw = Converter::toVector3d(P3Dw);
			Eigen::Matrix<double, 3, 1> eigCorrectedP3Dw = correctedSwr.map(Srw.map(eigP3Dw));

			cv::Mat cvCorrectedP3Dw = Converter::toCvMat(eigCorrectedP3Dw);
			pMP->SetWorldPos(cvCorrectedP3Dw);

			pMP->UpdateNormalAndDepth();
		}
	}

	int Optimizer::OptimizeSim3(KeyFrame *pKF1, KeyFrame *pKF2, std::vector<MapPoint *> &vpMatches1, BaseSLAM::Optimization::Sim3 &g2oS12, const float th2, const bool bFixScale)
	{
		g2o::SparseOptimizer optimizer;
		auto linear_solver = std::make_unique<::g2o::LinearSolverEigen<::g2o::BlockSolverX::PoseMatrixType>>();
		auto block_solver = std::make_unique<::g2o::BlockSolverX>(std::move(linear_solver));
		// create the optimization algorithm, such as Gauss-Newton, Gradient-Descent , Levenberg-Marquardt
		auto algorithm = new ::g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));
		optimizer.setAlgorithm(algorithm);

		// Calibration
		const cv::Mat &K1 = pKF1->K;
		const cv::Mat &K2 = pKF2->K;

		// Camera poses
		const cv::Mat R1w = pKF1->GetRotation();
		const cv::Mat t1w = pKF1->GetTranslation();
		const cv::Mat R2w = pKF2->GetRotation();
		const cv::Mat t2w = pKF2->GetTranslation();

		// Set Sim3 vertex
		auto vSim3 = new BaseSLAM::Optimization::VertexSim3Expmap();
		vSim3->_fix_scale = bFixScale;
		vSim3->setEstimate(g2oS12);
		vSim3->setId(0);
		vSim3->setFixed(false);
		vSim3->_principle_point1[0] = K1.at<float>(0, 2);
		vSim3->_principle_point1[1] = K1.at<float>(1, 2);
		vSim3->_focal_length1[0] = K1.at<float>(0, 0);
		vSim3->_focal_length1[1] = K1.at<float>(1, 1);
		vSim3->_principle_point2[0] = K2.at<float>(0, 2);
		vSim3->_principle_point2[1] = K2.at<float>(1, 2);
		vSim3->_focal_length2[0] = K2.at<float>(0, 0);
		vSim3->_focal_length2[1] = K2.at<float>(1, 1);
		optimizer.addVertex(vSim3);

		// Set MapPoint vertices
		const int N = vpMatches1.size();
		const std::vector<MapPoint*> vpMapPoints1 = pKF1->GetMapPointMatches();
		std::vector<BaseSLAM::Optimization::EdgeSim3ProjectXYZ*> vpEdges12;
		std::vector<BaseSLAM::Optimization::EdgeInverseSim3ProjectXYZ*> vpEdges21;
		std::vector<size_t> vnIndexEdge;

		vnIndexEdge.reserve(2 * N);
		vpEdges12.reserve(2 * N);
		vpEdges21.reserve(2 * N);

		const float deltaHuber = sqrt(th2);

		int nCorrespondences = 0;

		for (int i = 0; i<N; i++)
		{
			if (!vpMatches1[i])
				continue;

			MapPoint* pMP1 = vpMapPoints1[i];
			MapPoint* pMP2 = vpMatches1[i];

			const int id1 = 2 * i + 1;
			const int id2 = 2 * (i + 1);

			const int i2 = pMP2->GetIndexInKeyFrame(pKF2);

			if (pMP1 && pMP2)
			{
				if (!pMP1->isBad() && !pMP2->isBad() && i2 >= 0)
				{
					auto vPoint1 = new BaseSLAM::Optimization::VertexPoint();
					cv::Mat P3D1w = pMP1->GetWorldPos();
					cv::Mat P3D1c = R1w*P3D1w + t1w;
					vPoint1->setEstimate(Converter::toVector3d(P3D1c));
					vPoint1->setId(id1);
					vPoint1->setFixed(true);
					optimizer.addVertex(vPoint1);

					auto vPoint2 = new BaseSLAM::Optimization::VertexPoint();
					cv::Mat P3D2w = pMP2->GetWorldPos();
					cv::Mat P3D2c = R2w*P3D2w + t2w;
					vPoint2->setEstimate(Converter::toVector3d(P3D2c));
					vPoint2->setId(id2);
					vPoint2->setFixed(true);
					optimizer.addVertex(vPoint2);
				}
				else
					continue;
			}
			else
				continue;

			nCorrespondences++;

			// Set edge x1 = S12*X2
			Eigen::Matrix<double, 2, 1> obs1;
			const cv::KeyPoint &kpUn1 = pKF1->mvKeysUn[i];
			obs1 << kpUn1.pt.x, kpUn1.pt.y;

			auto e12 = new BaseSLAM::Optimization::EdgeSim3ProjectXYZ();
			e12->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id2)));
			e12->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
			e12->setMeasurement(obs1);
			const float &invSigmaSquare1 = pKF1->mvInvLevelSigma2[kpUn1.octave];
			e12->setInformation(Eigen::Matrix2d::Identity()*invSigmaSquare1);

			g2o::RobustKernelHuber* rk1 = new g2o::RobustKernelHuber();
			e12->setRobustKernel(rk1);
			rk1->setDelta(deltaHuber);
			optimizer.addEdge(e12);

			// Set edge x2 = S21*X1
			Eigen::Matrix<double, 2, 1> obs2;
			const cv::KeyPoint &kpUn2 = pKF2->mvKeysUn[i2];
			obs2 << kpUn2.pt.x, kpUn2.pt.y;

			auto e21 = new BaseSLAM::Optimization::EdgeInverseSim3ProjectXYZ();

			e21->setVertex(0, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(id1)));
			e21->setVertex(1, dynamic_cast<g2o::OptimizableGraph::Vertex*>(optimizer.vertex(0)));
			e21->setMeasurement(obs2);
			float invSigmaSquare2 = pKF2->mvInvLevelSigma2[kpUn2.octave];
			e21->setInformation(Eigen::Matrix2d::Identity()*invSigmaSquare2);

			g2o::RobustKernelHuber* rk2 = new g2o::RobustKernelHuber();
			e21->setRobustKernel(rk2);
			rk2->setDelta(deltaHuber);
			optimizer.addEdge(e21);

			vpEdges12.push_back(e12);
			vpEdges21.push_back(e21);
			vnIndexEdge.push_back(i);
		}

		// Optimize!
		optimizer.initializeOptimization();
		optimizer.optimize(5);

		// Check inliers
		int nBad = 0;
		for (size_t i = 0; i<vpEdges12.size(); i++)
		{
			auto e12 = vpEdges12[i];
			auto e21 = vpEdges21[i];
			if (!e12 || !e21)
				continue;

			if (e12->chi2()>th2 || e21->chi2()>th2)
			{
				size_t idx = vnIndexEdge[i];
				vpMatches1[idx] = static_cast<MapPoint*>(NULL);
				optimizer.removeEdge(e12);
				optimizer.removeEdge(e21);
				vpEdges12[i] = static_cast<BaseSLAM::Optimization::EdgeSim3ProjectXYZ*>(NULL);
				vpEdges21[i] = static_cast<BaseSLAM::Optimization::EdgeInverseSim3ProjectXYZ*>(NULL);
				nBad++;
			}
		}

		int nMoreIterations;
		if (nBad>0)
			nMoreIterations = 10;
		else
			nMoreIterations = 5;

		if (nCorrespondences - nBad<10)
			return 0;

		// Optimize again only with inliers

		optimizer.initializeOptimization();
		optimizer.optimize(nMoreIterations);

		int nIn = 0;
		for (size_t i = 0; i<vpEdges12.size(); i++)
		{
			auto e12 = vpEdges12[i];
			auto e21 = vpEdges21[i];
			if (!e12 || !e21)
				continue;

			if (e12->chi2()>th2 || e21->chi2()>th2)
			{
				size_t idx = vnIndexEdge[i];
				vpMatches1[idx] = static_cast<MapPoint*>(NULL);
			}
			else
				nIn++;
		}

		// Recover optimized Sim3
		auto vSim3_recov = static_cast<BaseSLAM::Optimization::VertexSim3Expmap*>(optimizer.vertex(0));
		g2oS12 = vSim3_recov->estimate();

		return nIn;
	}

}